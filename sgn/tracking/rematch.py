"""Is a new track an object known from before, that was moved?

Every `every` frames, each confirmed track b with min_hits views is compared with every dormant node a (its old place
was seen empty) that has not been matched since b appeared. A pair is ruled out when a was still seen at its place
after b appeared (presence check), or when their sizes differ too much.

  look    the mean over b's kept views of the most similar kept view of a (Node.views: all sides seen, not the last 8)
  shape   two-way distance of the parts both models show (geometry/overlap.py)
  score   0.45 look + 0.3 exp(-shape) + 0.25 exp(-size difference)

A pair merges when its score reaches the limit and beats the next-best candidate of both sides by `margin`.
Nodes that are only out of sight are not compared: without a look at the old place, look-alikes were merged far more
often than moved objects (docs/results.md).
"""
from __future__ import annotations

import numpy as np

from .config import RematchConfig
from .geometry import batched
from .geometry.overlap import two_way
from .memory import CONFIRMED, DORMANT, Memory, Node

GROWN = 1.25                        # a pair's shape is compared again when the new track has this much more views


def _size_diff(a: Node, b: Node) -> float:
    return float(np.abs(np.log(np.maximum(a.extent, 0.01)) - np.log(np.maximum(b.extent, 0.01))).sum())


class Rematcher:
    def __init__(self, cfg: RematchConfig):
        self.cfg = cfg
        self.shapes: dict[tuple[int, int], tuple[int, int, float]] = {}     # pair -> hits of a, of b, distance
        if cfg.enabled and batched.device().type == "cuda":       # the first call is slow: not in the first frames
            p = np.random.default_rng(0).random((64, 3), np.float32)
            two_way([p] * 8, [p] * 8, np.ones(8))

    def _shape(self, pairs: list[tuple[Node, Node]]) -> list[float]:
        def old(a, b):
            h = self.shapes.get((a.tid, b.tid))
            return h is not None and h[0] == a.hits and b.hits < GROWN * h[1]
        todo = [(a, b) for a, b in pairs if not old(a, b)]
        if todo:
            d = two_way([a.V for a, _ in todo], [b.V for _, b in todo], np.array([max(a.sp, b.sp) for a, b in todo]))
            for (a, b), x in zip(todo, d):
                self.shapes[a.tid, b.tid] = (a.hits, b.hits, float(x))
        return [self.shapes[a.tid, b.tid][2] for a, b in pairs]

    def candidates(self, mem: Memory) -> list[tuple[float, Node, Node]]:
        """(score, a, b) of the pairs that come near the limit, best first."""
        cfg, left = self.cfg, []
        gone = [n for n in mem.nodes if n.state == DORMANT]
        for b in mem.nodes if gone else ():
            if b.state != CONFIRMED or b.hits < cfg.min_hits:
                continue
            some = []
            for a in gone:
                if a.last_seen >= b.born or a.last_present >= b.born:
                    continue
                size = _size_diff(a, b)
                if size > cfg.size:
                    continue
                look = float((b.views @ a.views.T).max(1).mean())
                part = 0.45 * look + 0.25 * np.exp(-size)
                if part + 0.3 >= cfg.limit - cfg.margin:               # could still reach it with a perfect shape
                    some.append((part, a, b))
            left += sorted(some, key=lambda x: -x[0])[:cfg.top]
        d = self._shape([(a, b) for _, a, b in left])
        return sorted(((p + 0.3 * float(np.exp(-x)), a, b) for (p, a, b), x in zip(left, d) if x <= cfg.shape),
                      key=lambda x: -x[0])

    def step(self, mem: Memory, fi: int) -> None:
        cfg = self.cfg
        if fi % cfg.every:
            return
        scored = self.candidates(mem)
        ranked: dict[int, list[float]] = {}
        for s, a, b in scored:
            for t in (a.tid, b.tid):
                ranked.setdefault(t, []).append(s)
        used = set()
        for s, a, b in scored:
            if s < cfg.limit or a.tid in used or b.tid in used:
                continue
            if all(s >= ranked[t][0] and (len(ranked[t]) < 2 or s - ranked[t][1] >= cfg.margin) for t in (a.tid, b.tid)):
                mem.merge(a, b, fi)
                used |= {a.tid, b.tid}
