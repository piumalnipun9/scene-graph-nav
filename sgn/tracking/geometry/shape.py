"""Shape tests between a view's points and an object's voxel model (NumPy, one pair at a time).

An object's shape is a set of points V (its voxel cells' mean positions, geometry/voxels.py) with a spacing sp.
Distances are divided by max(sp, a floor), so a value means the same for a cup and a sofa.

  fit     one-direction: mean distance from each view point to the nearest model point, / sp. A partial view of the
          right object fits; sides of the model the view does not show are not penalised.
  align   the best turn about the vertical axis + shift that puts the model on the view, and the fit after it: a
          location-free shape test for objects that may have moved.

geometry/batched.py does the same for all pairs of a frame at once on the GPU.
"""
from __future__ import annotations

import numpy as np

YAWS = 12                           # turns tried by align (30 degrees apart)


def spacing(V: np.ndarray) -> float:
    """Mean nearest-neighbour distance between the model's points (m), at least 5 mm."""
    d = np.linalg.norm(V[:, None] - V[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    m = d.min(1)
    m = m[np.isfinite(m) & (m > 1e-6)]
    return float(max(m.mean(), 0.005)) if len(m) else 0.005


def fit(P: np.ndarray, V: np.ndarray, sp: float) -> float:
    return float(np.linalg.norm(P[:, None] - V[None], axis=-1).min(1).mean() / sp)


def _rotz(a: float) -> np.ndarray:
    ca, sa = np.cos(a), np.sin(a)
    return np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]], np.float32)


ROTS = np.stack([_rotz(a) for a in np.linspace(0, 2 * np.pi, YAWS, endpoint=False)])    # [YAWS, 3, 3]


def align(P: np.ndarray, V: np.ndarray, sp: float, iters: int = 3) -> float:
    """Relative fit after the best yaw + shift putting model V onto view points P (all yaws at once; the shift is
    refined by `iters` rounds of mean nearest-point offsets)."""
    cV, cP = V.mean(0), P.mean(0)
    W = np.einsum("yab,kb->yka", ROTS, V - cV) + cP                  # [Y, K, 3] model turned, centred on the view
    t = np.zeros((len(ROTS), 1, 3), np.float32)
    ar = np.arange(len(P))
    for _ in range(iters):
        d = P[None, :, None] - (W + t)[:, None]                        # [Y, n, K, 3]
        j = np.linalg.norm(d, axis=-1).argmin(2)                       # [Y, n] nearest model point
        t = t + d[np.arange(len(ROTS))[:, None], ar[None], j].mean(1, keepdims=True)
    cost = np.linalg.norm(P[None, :, None] - (W + t)[:, None], axis=-1).min(2).mean(1) / sp
    return float(cost.min())


def dense_points(P: np.ndarray) -> np.ndarray:
    """bool [n]: points that are not isolated (4th-nearest-neighbour distance < 2 x the median). Isolated points are
    depth noise at mask edges."""
    dP = np.linalg.norm(P[:, None] - P[None], axis=-1)
    np.fill_diagonal(dP, np.inf)
    kk = min(3, len(P) - 2)
    k4 = np.partition(dP, kk, 1)[:, kk]
    return k4 < 2 * np.median(k4)


def pad_stack(Vs: list[np.ndarray]) -> np.ndarray:
    """Stack models of different sizes by repeating each one's points cyclically up to the largest: nearest-point
    distances, and so fit and align, are unchanged."""
    k = max(len(V) for V in Vs)
    return np.stack([V if len(V) == k else V[np.arange(k) % len(V)] for V in Vs])


from ...core.camera import project_points  # noqa: E402,F401  (re-exported: shape.project_points)
