"""The relations stage of the pipeline: after the tracker has given every detection of a frame its identity, score the
pairs of tracked objects in view, and at the end pool all frames into on / in / near / mounted_on edges.

It reuses what perception and tracking already computed: the frame's DINOv3 ViT-S+/16 map (672 px, the backbone the
relation head was trained on) and each track's voxel shape points (memory Node.V) for the 3D cues. Only the
relation head, the cues and the floor / ceiling / wall regions (from depth) run on top. The world frame must be
gravity-aligned with z up (Infinigen and the dynamic houses are; see docs/relations.md).

    stage = RelationStage(load_config("configs/relations.yaml"))
    for each frame:  ids = tracker.step(frame, dets);  stage.step(record, ids, tracker.mem, depth)
    edges = stage.edges(tracker.mem.resolve, labels)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .infer import RelateAnything3D
from ..core.structures import one_per_track
from .scores import PairScores
from ..structure import structure_name


@dataclass
class RelationsConfig:
    head: str = "models/relate3d_head.pt"   # RelateAnything3D head
    structure: bool = True          # floor / ceiling / wall regions from depth
    every: int = 1                  # score every n-th processed frame (the pooled graph needs only a few views)
    min_hits: int = 2               # tracks with fewer matched detections are left out of the graph
    thresholds: dict = field(default_factory=dict)   # per relation; empty = the head's validation thresholds
    device: str = "cuda"


def load_config(path: str | None = None, device: str | None = None) -> RelationsConfig:
    cfg = RelationsConfig()
    if path:
        import yaml
        for k, v in (yaml.safe_load(open(path)) or {}).items():
            if not hasattr(cfg, k):
                raise KeyError(f"{path}: unknown relations setting {k!r}")
            setattr(cfg, k, v)
    if device:
        cfg.device = device
    return cfg


class RelationEdges:
    """Scored frames -> edges between tracks. The scores come from add()."""

    def __init__(self, cfg: RelationsConfig):
        self.cfg = cfg
        self.rel = PairScores(thresholds=cfg.thresholds or None)
        self.ms: list[float] = []
        self.frames: list[int] = []         # processed-frame index of every scored frame

    def add(self, frame: int, sub, obj, scores, ms: float) -> None:
        self.rel.add(sub, obj, scores)
        self.frames.append(frame)
        self.ms.append(ms)

    structure_name = staticmethod(structure_name)

    def place(self, i: int):
        """World centre and size of a floor / ceiling / wall."""
        s = getattr(self.rel, "structure", None)
        return s.place(i) if s is not None else None

    @property
    def floor_z(self) -> float | None:
        """Height of the floor, once it was seen."""
        return self.rel.structure.floor_z if self.rel.structure is not None else None

    def edges(self, resolve, labels: dict | None = None, hits: dict | None = None, span: dict | None = None) -> list[dict]:
        """Edges over every frame, with ids resolved through later merges: [{subject, relation, object, score,
        subject_label, object_label}]. hits: {track id: matched detections}, to leave out short-lived tracks.
        span: {track id: (first, last processed frame)}: only these tracks (and floor / walls), and only from frames
        inside the spans of both."""
        keep = None if span is None else self._within(span)
        pool = self.rel.pooled(resolve=resolve, keep=keep)
        out = []
        for s, r, o in sorted(self.rel.graph_of(pool)):
            if hits is not None and any(structure_name(x) is None and hits.get(x, 0) < self.cfg.min_hits
                                        for x in (s, o)):
                continue
            sc = max(pool.get((s, o), {}).get(r, 0.0), pool.get((o, s), {}).get(r, 0.0) if r == "near" else 0.0)
            out.append({"subject": int(s), "relation": r, "object": int(o), "score": round(float(sc), 4),
                        "subject_label": self.rel.name(s, labels), "object_label": self.rel.name(o, labels)})
        return out

    def _within(self, span: dict):
        def keep(frames, sub, obj):
            f = np.asarray(self.frames)[frames]
            ok = np.ones(len(f), bool)
            for ids in (sub, obj):
                u, inv = np.unique(ids, return_inverse=True)
                lim = np.array([(0, 1 << 60) if structure_name(int(i)) else span.get(int(i), (1, 0)) for i in u]).reshape(-1, 2)
                ok &= (f >= lim[inv, 0]) & (f <= lim[inv, 1])
            return ok
        return keep

    def timing(self) -> dict:
        return {"relation_frames": len(self.ms),
                "relation_ms_median": round(float(np.median(self.ms)), 1) if self.ms else None}

class RelationStage(RelationEdges):
    def __init__(self, cfg: RelationsConfig, structure=None):
        """structure: the pipeline's Structure (sgn.structure), updated before step(); None: one of its own."""
        self.cfg, self.shared = cfg, structure is not None and cfg.structure
        head = Path(cfg.head).expanduser()
        if not head.exists():
            raise FileNotFoundError(f"relation head {head} not found (configs/relations.yaml: head)")
        self.rel = RelateAnything3D(head=head, device=cfg.device, structure=structure if self.shared else cfg.structure,
                                    thresholds=cfg.thresholds or None)
        if not (self.rel.use3d and self.rel.dinov3):
            raise ValueError(f"{head}: expected a RelateAnything3D head with the DINOv3 adapter and the 3D branch")
        self.ms: list[float] = []
        self.n = 0
        self.frames: list[int] = []         # processed-frame index of every scored frame

    def step(self, record, ids: list[int], mem, depth: np.ndarray) -> None:
        """record: perception's FrameRecord (full-resolution masks and DINOv3 map); ids: the tracker's identity of
        each detection; mem: the tracker's memory (shape points of every track); depth: metres, full resolution."""
        self.n += 1
        if (self.n - 1) % self.cfg.every or record.masks is None or record.fmap_full is None:
            return
        t = time.perf_counter()
        f = record.frame
        cur = [mem.resolve(int(i)) for i in ids]                  # merges in this step already applied
        nodes = {n.tid: n for n in mem.nodes}
        keep = [k for k in one_per_track(cur, record.masks) if cur[k] in nodes]
        points = {i: nodes[i].V for i in set(cur) if i in nodes and len(nodes[i].V)}
        self.rel.frame(None, record.masks[keep], [cur[k] for k in keep], depth=depth, K=f.K, c2w=f.c2w,
                       points=points, fmap=record.fmap_full,
                       regions=self.rel.structure.regions if self.shared else None)
        self.frames.append(f.index)
        self.ms.append(1000 * (time.perf_counter() - t))
