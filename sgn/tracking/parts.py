"""One object, one node: copies and loose pieces of an object become part of it, also when a detector drew both in one image.

A detector outlines a couch and, in the same image, its back or a cushion; or half of the couch now and the other half later.
Each outline can get a node. Two nodes are one object if

  inside     where both were detected, the mask of the smaller one mostly lay INSIDE the whole mask of the larger one (before the
             masks were cut to be disjoint: Detection.inside), and the smaller one's voxels lie on the larger one.
             A book does not lie inside the mask of its shelf: a good mask of the shelf leaves it out.
  same space each one's voxels lie on the other, they look alike, and they were hardly ever detected together.

The larger one absorbs the smaller (Memory.absorb) and remembers what it looks like: when that piece is outlined again inside the
whole, it is the whole's (owner()), not a new object. So two detections of a frame can have the same id.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from .config import PartsConfig
from .memory import CONFIRMED, Memory, Node


def lies_on(a: Node, b: Node) -> float:
    """Share of a's voxels that lie on b."""
    return float((cKDTree(b.V).query(a.V)[0] <= max(0.03, a.sp, b.sp)).mean())


def _apart(a: Node, b: Node, gap: float = 0.05) -> bool:
    return bool((a.V.min(0) - gap > b.V.max(0)).any() or (b.V.min(0) - gap > a.V.max(0)).any())


class Parts:
    def __init__(self, cfg: PartsConfig):
        self.cfg = cfg
        self.inside: Counter = Counter()            # (track, track it lay in) -> frames
        self.together: Counter = Counter()          # {two tracks} -> frames in which both were detected
        self.n_alias = 0

    # ------------------------------------------------------------------------------------------------ one frame
    def owner(self, det, who: list, dets: list) -> Node | None:
        """The object that a detection matched to nothing is a known piece of. who: node of each detection, or None."""
        for j in det.inside:
            n = who[j]
            if n is not None and n.parts is not None and float((n.parts @ det.token).max()) >= self.cfg.known:
                on = cKDTree(n.V).query(det.dense[:64])[0] <= max(0.05, 1.5 * n.sp)
                if on.mean() >= self.cfg.share:
                    return n
        return None

    def note(self, ids: list[int], dets: list) -> None:
        for i, d in enumerate(dets):
            for j in {ids[j] for j in d.inside} - {ids[i]}:
                self.inside[ids[i], j] += 1
        now = sorted(set(ids))
        for k, a in enumerate(now):
            for b in now[k + 1:]:
                self.together[a, b] += 1

    def _follow(self, mem: Memory) -> None:
        """Counts of tracks that were merged go to the track they are now."""
        if len(mem.alias) == self.n_alias:
            return
        self.n_alias = len(mem.alias)
        for name in ("inside", "together"):
            out: Counter = Counter()
            for (a, b), n in getattr(self, name).items():
                a, b = mem.resolve(a), mem.resolve(b)
                if a != b:
                    out[(a, b) if name == "inside" or a < b else (b, a)] += n
            setattr(self, name, out)

    # ------------------------------------------------------------------------------------------------ joining
    def one(self, a: Node, b: Node) -> bool:
        """Is a, the smaller one, the same object as b?"""
        c = self.cfg
        within, back = self.inside[a.tid, b.tid], self.inside[b.tid, a.tid]
        both = self.together[min(a.tid, b.tid), max(a.tid, b.tid)]
        piece = within + back >= max(c.min_inside, c.inside * both, c.inside_hits * a.hits) and a.hits <= c.hits * b.hits \
            and (b.room < c.room or a.room >= b.room)
        rare = both - within - back <= c.together * min(a.hits, b.hits)
        if not piece and not rare:
            return False
        look = float((a.looks() @ b.looks().T).max())
        if look < (c.piece_app if piece else c.same_app):
            return False
        on = lies_on(a, b)
        if both == 0 and a.hits <= b.hits and look >= c.cover_app and on >= c.cover_share:
            return True
        if (piece or rare and look >= c.alike) and on >= (c.share if piece else c.alike_share):
            return True
        if not rare or look < c.same_app or on < c.same_min:
            return False
        rev = lies_on(b, a)
        return min(on, rev) >= c.same_min and max(on, rev) >= c.same_max

    def held(self, mem: Memory) -> set[int]:
        """Nodes not to show yet: hardly detected so far, lying on a larger object, and a sizeable share of it or once inside its
        mask. Most are stray outlines of that object; a real thing is shown a few images later."""
        c = self.cfg
        live = [n for n in mem.nodes if n.state == CONFIRMED and len(n.V) > 1]
        size = {n.tid: float(np.linalg.norm(n.V.max(0) - n.V.min(0))) for n in live}

        def stray(a: Node, b: Node) -> bool:
            return size[a.tid] < size[b.tid] and a.hits < b.hits and not _apart(a, b) \
                and (size[a.tid] >= c.hold_size * size[b.tid] or self.inside[a.tid, b.tid] >= c.hold_inside) \
                and lies_on(a, b) >= c.hold_share
        return {a.tid for a in live if a.hits <= c.hold_hits and any(stray(a, b) for b in live)}

    def step(self, mem: Memory, fi: int, now: bool = False) -> None:
        if fi % self.cfg.every and not now:
            return
        self._follow(mem)
        live = [n for n in mem.nodes if n.state == CONFIRMED and len(n.V) > 1]
        size = {n.tid: float(np.linalg.norm(n.V.max(0) - n.V.min(0))) for n in live}
        live.sort(key=lambda n: size[n.tid])
        gone = set()
        for k, a in enumerate(live):                # the smallest first, into the smallest that it is a part of
            for b in live[k + 1:]:
                if b.tid not in gone and max(a.last_seen, b.last_seen) > fi - self.cfg.every and not _apart(a, b) and self.one(a, b):
                    mem.absorb(b, a, fi, self.cfg.looks)
                    gone.add(a.tid)
                    self._follow(mem)
                    break
