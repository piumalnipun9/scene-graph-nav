"""3D object tracker: gives every object mask of a posed RGB-D sequence a persistent identity.

Per frame (Tracker.step):
  1. cues        every (detection, node) pair: 2D overlap of the node's projected shape with the mask, appearance
                 (DINOv3, and SigLIP if sig_weight > 0), 3D distance, shape fit, aligned shape fit for nodes that may have moved
                 (association/cues.py)
  2. assignment  one score per pair (same place, or relocated for dormant nodes) and one Hungarian problem with a
                 "new object" option per detection (association/scoring.py)
  3. relocation  detections left new are tested against known objects whose old place is empty
                 (association/relocation.py)
  4. memory      matched nodes are updated, the rest of the detections start tentative nodes; nodes that should be
                 visible but were not matched lose existence unless the presence check still sees them, and end
                 dormant (confirmed) or deleted (tentative) (memory.py, association/presence.py)
  5. merging     moved objects' new tracks merge into their old identity (rematch.py); split nodes of one object
                 merge (merging.py), copies and pieces join the object they belong to (parts.py)
Identities merged away are rewritten at the end (Tracker.final_ids), so each object keeps one id.

Run on a sequence:  python main.py --source <sequence> --out <dir>   (perception + tracking, repository root)
"""
from __future__ import annotations

from functools import partial

import numpy as np

from .association.cues import PairCues, node_visibility, pair_cues, unpack
from .association.presence import mask_weight, region_feature, should_be_visible, still_there
from .association.relocation import relocate
from .association.scoring import assign, score_matrix
from .config import TrackerConfig
from .geometry import batched, shape
from .memory import DORMANT, Memory
from .merging import merge_moved, note_distinct, same_place_merge
from .parts import Parts
from .rematch import Rematcher
from ..core.structures import Detection, Frame


def prepare(frame: Frame, dets: list[Detection], cfg: TrackerConfig) -> None:
    """What the memory needs of each detection and that depends on nothing else, so it can be done ahead of tracking:
    its non-isolated points, those of its main clusters, and the presence reference."""
    if frame.fmap is not None:                          # once here, not once per region (stored as float16)
        frame.fmap = np.asarray(frame.fmap, np.float32)
    mem = Memory(cfg.shape, cfg.life)
    for d in dets:
        d.cover_ok = shape.dense_points(d.dense)
        d.clean = mem._view_points(d)
        if cfg.presence.enabled and frame.fmap is not None:
            d.pref = region_feature(frame.fmap, mask_weight(unpack(d.mask_q, frame.shape), frame.fmap.shape[0]))


class Tracker:
    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        batched.set_device(self.cfg.device)
        self.mem = Memory(self.cfg.shape, self.cfg.life)
        self.rematcher = Rematcher(self.cfg.rematch)
        self.parts = Parts(self.cfg.parts) if self.cfg.parts.enabled else None
        if self.parts is not None and self.cfg.parts.hold_hits:
            self.mem.held = partial(self.parts.held, self.mem)

    def step(self, frame: Frame, dets: list[Detection]) -> list[int]:
        """Track one frame. Returns the identity given to each detection (before later merges: see final_ids)."""
        cfg, mem, fi = self.cfg, self.mem, frame.index
        if frame.fmap is not None:
            frame.fmap = np.asarray(frame.fmap, np.float32)
        if cfg.score.sig_weight == 0:
            for d in dets:
                d.sig = None
        if dets and dets[0].clean is None:
            prepare(frame, dets, cfg)
        nodes = list(mem.nodes)
        cues = pair_cues(dets, nodes, frame) if dets and nodes else None
        vis = np.stack([cues.inview, cues.visible], 1) if cues is not None else node_visibility(nodes, frame)

        # 2-3. assignment, then relocation of what is left new
        if cues is not None:
            a = assign(score_matrix(cues, cfg.score), cfg.score.new_threshold)
            if cfg.reloc.enabled:
                a = relocate(a, cues, dets, nodes, frame, cfg.reloc, cfg.score, cfg.presence)
        else:
            a = np.full(len(dets), -1)

        # 4. memory: matches, new nodes, misses
        ids, matched = [], set()
        who = [nodes[j] if j >= 0 else None for j in a]
        for i, d in enumerate(dets):
            j = a[i]
            if j >= 0 and nodes[j].tid not in matched:
                n = nodes[j]
                mem.update(n, d, fi)
            elif self.parts is not None and d.inside and (n := self.parts.owner(d, who, dets)) is not None:
                pass                                        # a known piece of an object seen in this frame
            else:
                n = mem.new(d, fi)
            matched.add(n.tid)
            ids.append(n.tid)
        for j, n in enumerate(nodes):
            if n.tid in matched or n.state == DORMANT or not should_be_visible(*vis[j]):
                continue
            if still_there(n, frame, cfg.presence):
                n.present += 1
                n.last_present = fi
                continue
            mem.miss(n, fi)

        # 5. merging
        m = cfg.merge
        if cfg.rematch.enabled:
            self.rematcher.step(mem, fi)
        elif m.moved:
            merge_moved(mem, fi, m, cfg.score.sig_weight, cfg.life.confirm_hits)
        if m.same_place:
            note_distinct(mem, fi, frame.shape)
            same_place_merge(mem, fi, m, cfg.score.sig_weight)
        if self.parts is not None:
            self.parts.note(ids, dets)
            self.parts.step(mem, fi)
        return ids

    def finish(self, fi: int) -> None:
        """After the last frame: join what was waiting for the next look (parts.py)."""
        if self.parts is not None:
            self.parts.step(self.mem, fi, now=True)

    def final_ids(self, ids) -> np.ndarray:
        """Rewrite ids given earlier to the identity they ended up in (merged tracks carry the older id)."""
        return np.array([self.mem.resolve(int(t)) for t in ids], np.int64)


def track_sequence(frames_and_dets, cfg: TrackerConfig | None = None, n_rows: int | None = None, after_step=None):
    """Run the tracker over (Frame, [Detection], rows) items. rows: where each detection's id goes in the output
    (e.g. cache rows). after_step(ids, tracker): called after every frame (later stages, e.g. relations).
    -> (final ids [n_rows], Tracker)."""
    trk = Tracker(cfg)
    out, where, fi = [], [], 0
    for frame, dets, rows in frames_and_dets:
        ids, fi = trk.step(frame, dets), frame.index
        if after_step is not None:
            after_step(ids, trk)
        out += ids
        where += list(rows)
    trk.finish(fi)
    pred = np.full(n_rows if n_rows is not None else len(out), -1, np.int64)
    pred[np.asarray(where, int)] = trk.final_ids(out)
    return pred, trk
