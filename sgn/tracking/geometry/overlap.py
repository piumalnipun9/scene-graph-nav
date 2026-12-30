"""Two-way shape distance between two voxel models that may each show other sides of one object.

The newer model B is compared with the older A under YAWS turns about the vertical axis. For each turn the shift is
refined by nearest points in both directions, using only the KEEP share that fits best: what one of the models does not
show has no partner in the other and must not pull it away. The distance is the mean over that share, in units of the
coarser model's spacing, of the worse direction: a cup's points all lie on some part of a table, but not the reverse.
"""
from __future__ import annotations

import numpy as np
import torch

from . import batched

YAWS, ITERS, KEEP, POINTS, CHUNK = 24, 8, 0.6, 192, 48


def _sample(V: np.ndarray) -> np.ndarray:
    n = len(V)
    return V[np.linspace(0, n - 1, POINTS).astype(int) if n >= POINTS else np.arange(POINTS) % n]


@torch.no_grad()
def two_way(A: list[np.ndarray], B: list[np.ndarray], sp: np.ndarray) -> np.ndarray:
    """Models A[i], B[i] [n, 3] and their coarser spacing sp[i] (m) -> distance [len(A)]."""
    dev, out = batched.device(), []
    ang = torch.arange(YAWS, device=dev) * 2 * np.pi / YAWS
    c, s, o = ang.cos(), ang.sin(), torch.zeros(YAWS, device=dev)
    R = torch.stack([torch.stack([c, -s, o], -1), torch.stack([s, c, o], -1), torch.stack([o, o, o + 1], -1)], 1)
    k = int(KEEP * POINTS)

    def middle(x):
        return (x.amax(-2, keepdim=True) + x.amin(-2, keepdim=True)) / 2

    for i in range(0, len(A), CHUNK):
        a, b = (torch.as_tensor(np.stack([_sample(v) for v in X[i:i + CHUNK]]), dtype=torch.float32, device=dev)
                for X in (A, B))
        a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
        W = torch.einsum("yac,bkc->byka", R, a)                             # [P, Y, n, 3] A turned
        Bx = b[:, None].expand(-1, YAWS, -1, -1)
        best = None
        for t in (torch.zeros(len(a), YAWS, 1, 3, device=dev), middle(b)[:, None] - middle(W)):   # two starts
            for _ in range(ITERS):
                d = torch.cdist(Bx, W + t)
                m, j = d.min(-1)
                m2, j2 = d.min(-2)
                e = Bx - torch.gather(W + t, 2, j[..., None].expand(-1, -1, -1, 3))
                e2 = torch.gather(Bx, 2, j2[..., None].expand(-1, -1, -1, 3)) - (W + t)
                w = (m <= m.kthvalue(k, -1, True).values).float()[..., None]
                w2 = (m2 <= m2.kthvalue(k, -1, True).values).float()[..., None]
                t = t + ((e * w).sum(2, True) + (e2 * w2).sum(2, True)) / (w.sum(2, True) + w2.sum(2, True))
            d = torch.cdist(Bx, W + t)
            ba, ab = (d.min(q).values.topk(k, -1, largest=False).values.mean(-1) for q in (-1, -2))
            y = (ba + ab).argmin(1, True)
            f = torch.stack([(ba + ab).gather(1, y)[:, 0], torch.maximum(ba, ab).gather(1, y)[:, 0]])
            best = f if best is None else torch.where(f[0] < best[0], f, best)
        out.append(best[1].cpu().numpy() / sp[i:i + CHUNK])
    return np.concatenate(out) if out else np.zeros(0)
