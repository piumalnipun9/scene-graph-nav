"""A* on a 2D grid with a cost per cell, to the nearest of a set of goal cells."""
from __future__ import annotations

import heapq

import numpy as np
from scipy.ndimage import distance_transform_edt

STEPS = [(dx, dy, float(np.hypot(dx, dy))) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


def astar(free: np.ndarray, cost: np.ndarray, start: tuple[int, int], goals: np.ndarray):
    """free [nx, ny] bool; cost [nx, ny] >= 1, per cell of distance; goals [nx, ny] bool. 8 neighbours; a diagonal step
    needs both cells beside it free. -> [n, 2] cells from start to the cheapest goal, or None."""
    goals = goals & free
    if not free[start] or not goals.any():
        return None
    nx, ny = free.shape
    guess = distance_transform_edt(~goals).ravel().tolist()     # straight distance to the nearest goal: never too high
    ok, c, goal = free.ravel().tolist(), cost.ravel().tolist(), goals.ravel().tolist()
    s = start[0] * ny + start[1]
    g, prev, done = {s: 0.0}, {s: -1}, set()
    heap = [(guess[s], s)]
    while heap:
        _, a = heapq.heappop(heap)
        if a in done:
            continue
        if goal[a]:
            out = []
            while a >= 0:
                out.append(divmod(a, ny))
                a = prev[a]
            return np.array(out[::-1])
        done.add(a)
        x, y = divmod(a, ny)
        for dx, dy, step in STEPS:
            i, j = x + dx, y + dy
            if not (0 <= i < nx and 0 <= j < ny):
                continue
            b = i * ny + j
            if not ok[b] or b in done or (dx and dy and not (ok[x * ny + j] and ok[i * ny + y])):
                continue
            new = g[a] + step * 0.5 * (c[a] + c[b])
            if new < g.get(b, np.inf):
                g[b], prev[b] = new, a
                heapq.heappush(heap, (new + guess[b], b))
    return None


def line_cells(a, b) -> np.ndarray:
    """Cells on the straight line between two cells, sampled every quarter cell."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = int(np.ceil(4 * np.abs(b - a).max())) + 1
    return np.unique(np.floor(a + 0.5 + (b - a) * np.linspace(0, 1, n)[:, None]).astype(int), axis=0)


def shorten(path: np.ndarray, free: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Fewer waypoints: straight pieces through free cells that are no closer to obstacles than the path they replace."""
    keep, i = [0], 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1:
            c = line_cells(path[i], path[j])
            if free[c[:, 0], c[:, 1]].all() and cost[c[:, 0], c[:, 1]].max() <= cost[tuple(path[i:j + 1].T)].max() + 1e-6:
                break
            j -= 1
        keep.append(j)
        i = j
    return path[keep]
