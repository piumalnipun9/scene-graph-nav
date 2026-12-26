"""World points and normals of a depth image, and point sets with one point per voxel (3D cues of the relations)."""
from __future__ import annotations

import numpy as np

CELL = 0.05


def world_grid(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, ds: int):
    """World points [h, w, 3] and validity of a metric depth image subsampled by ds (pixel centres)."""
    d = depth[ds // 2::ds, ds // 2::ds]
    h, w = d.shape
    u = (np.arange(w) * ds + ds // 2)[None].repeat(h, 0)
    v = (np.arange(h) * ds + ds // 2)[:, None].repeat(w, 1)
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)
    return pc @ c2w[:3, :3].T + c2w[:3, 3], d > 0


def normals(P: np.ndarray, valid: np.ndarray, cam: np.ndarray):
    """Unit normals (towards the camera) of a point grid, and where they are defined."""
    n = np.zeros_like(P)
    c = np.cross(P[1:-1, 2:] - P[1:-1, :-2], P[2:, 1:-1] - P[:-2, 1:-1])
    n[1:-1, 1:-1] = c / (np.linalg.norm(c, axis=-1, keepdims=True) + 1e-9)
    n[((cam - P) * n).sum(-1) < 0] *= -1
    ok = valid.copy()
    ok[1:-1, 1:-1] &= valid[2:, 1:-1] & valid[:-2, 1:-1] & valid[1:-1, 2:] & valid[1:-1, :-2]
    ok[[0, -1]] = False
    ok[:, [0, -1]] = False
    return n, ok


class VoxelPoints:
    """Points per id, one per CELL-sized cell (first point kept), at most max_pts per id."""

    def __init__(self, cell: float = CELL, max_pts: int = 20000):
        self.cell, self.max_pts = cell, max_pts
        self.pts, self.keys = {}, {}

    def add(self, i: int, p: np.ndarray) -> None:
        if not len(p) or len(self.pts.get(i, ())) >= self.max_pts:
            return
        c = np.floor(p / self.cell).astype(np.int64) + (1 << 20)
        k = (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]
        k, first = np.unique(k, return_index=True)
        old = self.keys.get(i, np.zeros(0, np.int64))
        new = ~np.isin(k, old, assume_unique=True)
        if new.any():
            self.keys[i] = np.union1d(old, k[new])
            self.pts[i] = np.concatenate([self.pts.get(i, np.zeros((0, 3))), p[first[new]]])

    def drop(self, i: int) -> np.ndarray:
        self.keys.pop(i, None)
        return self.pts.pop(i, np.zeros((0, 3)))

    def __getitem__(self, i):
        return self.pts[i]

    def get(self, i, default=None):
        return self.pts.get(i, default)
