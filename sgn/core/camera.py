"""Pinhole camera helpers shared by every stage. Conventions: OpenCV camera axes (x right, y down, z forward),
poses are 4x4 camera-to-world, K is 3x3, depth is metric (0 = no measurement), pixel centres at +0.5."""
from __future__ import annotations

import numpy as np


def backproject(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """World points [n, 3] of the mask's pixels with valid depth (pixel centres)."""
    v, u = np.nonzero(mask & (depth > 0))
    z = depth[v, u]
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], 1) @ c2w[:3, :3].T + c2w[:3, 3]


def project_points(P: np.ndarray, c2w: np.ndarray, K: np.ndarray, depth_q: np.ndarray, q: int,
                   tol_m: float = 0.10, tol_rel: float = 0.05):
    """World points -> (u, v) pixel indices at 1/q resolution, in-image mask, and visible mask (in the image and not
    behind the observed surface by more than max(tol_m, tol_rel x depth))."""
    h, w = depth_q.shape
    w2c = np.linalg.inv(c2w)
    p = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = p[:, 2]
    front = z > 0.05
    zs = np.where(front, z, 1.0)
    ui = np.floor((K[0, 0] * p[:, 0] / zs + K[0, 2]) / q).astype(int)
    vi = np.floor((K[1, 1] * p[:, 1] / zs + K[1, 2]) / q).astype(int)
    inimg = front & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    vis = inimg.copy()
    if inimg.any():
        d = depth_q[vi[inimg], ui[inimg]].astype(np.float32)
        zz = z[inimg]
        occluded = (d > 0) & (zz > d + np.maximum(tol_m, tol_rel * zz))
        vis[np.nonzero(inimg)[0][occluded]] = False
    return ui, vi, inimg, vis
