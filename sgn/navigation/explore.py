"""Where to go to see more: edges of the known floor that the robot can reach."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, label

from .planner import UNKNOWN, Planner

MIN_EDGE_M = 0.4                    # shorter edges are gaps in the depth image, not a way on
CROSS, SQUARE = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool), np.ones((3, 3), bool)


@dataclass
class Frontier:
    cell: np.ndarray                # [2] where to stand
    look: np.ndarray                # [2] middle of the unknown cells beside the edge
    size_m: float                   # length of the edge
    walk_m: float                   # about how far it is to walk


def walk_cells(free: np.ndarray, start: tuple) -> np.ndarray:
    """Steps from start to every free cell (sides and corners in turn, so about the real distance); -1 = not reachable."""
    out = np.full(free.shape, -1, np.int32)
    now = np.zeros(free.shape, bool)
    now[tuple(start)] = True
    k = 0
    while True:
        new = now & (out < 0)
        if not new.any():
            return out
        out[new] = k
        k += 1
        now = binary_dilation(new, SQUARE if k % 2 else CROSS) & free


def frontiers(planner: Planner, start: tuple) -> list[Frontier]:
    """start: a free cell of the planner. Nearest first."""
    s, state = planner.s, planner.m.state
    unknown = np.pad(state == UNKNOWN, 1, constant_values=True)         # beyond the grid nothing is known
    steps = walk_cells(planner.free, start)
    edge = (steps >= 0) & binary_dilation(unknown, CROSS)[1:-1, 1:-1]
    parts, n = label(edge, SQUARE)
    out = []
    for i in range(1, n + 1):
        c = np.argwhere(parts == i)
        if len(c) * s < MIN_EDGE_M:
            continue
        cell = c[((c - c.mean(0)) ** 2).sum(1).argmin()]
        u = np.argwhere(unknown) - 1
        near = u[np.abs(u - cell).max(1) * s <= 0.5]
        d = near.mean(0) if len(near) else cell + 1
        out.append(Frontier(cell, d, len(c) * s, float(steps[tuple(cell)]) * s))
    return sorted(out, key=lambda f: f.walk_m)


def best(found: list[Frontier], to: np.ndarray | None = None, s: float = 0.05) -> Frontier | None:
    """A long edge is worth a detour of up to 2 m; with `to` (a cell), those on the way there come first."""
    def cost(f):
        return f.walk_m - min(f.size_m, 2.0) + (0.0 if to is None else float(np.linalg.norm(f.cell - to)) * s)
    return min(found, key=cost, default=None)
