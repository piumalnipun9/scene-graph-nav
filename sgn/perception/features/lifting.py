"""From a mask + depth + camera to the 3D quantities of a detection, and the reduced-resolution 2D maps.

  object_geometry   centroid and extent from the eroded mask (edge pixels often carry background depth), and the
                    "dense" points: farthest-point samples of the whole mask, ordered so every prefix is well spread
  lift_objects_gpu  the same for all masks of a frame at once (CUDA; farthest-point sampling as one CUDA graph)
  quarter_depth     depth at 1/q resolution, keeping the nearest surface of each block (for occlusion tests)
  quarter_mask      mask at 1/q resolution (a block is on if at least half of it is)
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from ...core.camera import backproject

MAX_GEO_POINTS = 2048               # points used for centroid / extent (random subset)
FPS_INPUT = 4096                    # points the farthest-point sampling starts from (random subset)


def fps(p: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Farthest-point sampling of k points; the order is the sampling order. Fewer than k points: resampled."""
    if len(p) <= k:
        return p[rng.choice(len(p), k, replace=True)]
    sel = [int(rng.integers(len(p)))]
    d = np.linalg.norm(p - p[sel[0]], axis=1)
    for _ in range(k - 1):
        j = int(d.argmax())
        sel.append(j)
        d = np.minimum(d, np.linalg.norm(p - p[j], axis=1))
    return p[sel]


def object_geometry(depth, K, c2w, mask, rng, n_dense: int = 256) -> dict | None:
    """centroid [3], extent [3] (5-95 % range per world axis), dense [n_dense, 3]; None if under 10 points."""
    m = mask
    e = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if e.sum() >= 30:
        m = e
    p = backproject(depth, K, c2w, m)
    if len(p) < 10:
        return None
    if len(p) > MAX_GEO_POINTS:
        p = p[rng.choice(len(p), MAX_GEO_POINTS, replace=False)]
    lo, hi = np.percentile(p, 5, 0), np.percentile(p, 95, 0)
    full = backproject(depth, K, c2w, mask)
    full = full[rng.choice(len(full), min(len(full), FPS_INPUT), replace=False)]
    return dict(centroid=p.mean(0).astype(np.float32), extent=(hi - lo).astype(np.float32),
                dense=fps(full, n_dense, rng).astype(np.float32))


def quarter_depth(depth, q: int) -> np.ndarray:
    if isinstance(depth, torch.Tensor):
        d = torch.where(depth > 0, depth, torch.inf)
        d = -torch.nn.functional.max_pool2d(-d[None, None], q)[0, 0]
        return torch.where(torch.isfinite(d), d, 0).half().cpu().numpy()
    H, W = depth.shape
    d = depth[: H // q * q, : W // q * q].reshape(H // q, q, W // q, q).transpose(0, 2, 1, 3).reshape(H // q, W // q, -1)
    d = np.where(d > 0, d, np.inf).min(-1)
    return np.where(np.isfinite(d), d, 0).astype(np.float16)


def quarter_masks(masks, q: int) -> np.ndarray:
    """[N, H, W] bool -> [N, H/q, W/q] bool."""
    if isinstance(masks, torch.Tensor):
        return (torch.nn.functional.avg_pool2d(masks[:, None].float(), q)[:, 0] >= 0.5).cpu().numpy()
    N, H, W = masks.shape
    return masks[:, : H // q * q, : W // q * q].reshape(N, H // q, q, W // q, q).mean((2, 4)) >= 0.5


# ----------------------------------------------------------------------------------------------- GPU version
FPS_BATCH = 32


class _FPSGraph:
    """Farthest-point sampling of k points from up to `batch` clouds of exactly FPS_INPUT points, captured once as
    a CUDA graph (the k sequential steps replay as one launch instead of thousands of small kernels)."""

    def __init__(self, k: int, device: torch.device, batch: int = FPS_BATCH):
        self.k, self.batch = k, batch
        self.X = torch.zeros(batch, FPS_INPUT, 3, device=device)
        self.start = torch.zeros(batch, dtype=torch.long, device=device)
        self.sel = torch.zeros(batch, k, dtype=torch.long, device=device)
        self.ar = torch.arange(batch, device=device)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._body()                                # warm-up before capture
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._body()

    def _body(self):
        X, ar = self.X, self.ar
        j = self.start
        self.sel[:, 0] = j
        d = ((X - X[ar, j][:, None]) ** 2).sum(-1)
        for s in range(1, self.k):
            j = d.argmax(1)
            self.sel[:, s] = j
            d = torch.minimum(d, ((X - X[ar, j][:, None]) ** 2).sum(-1))

    def __call__(self, clouds: torch.Tensor, starts: list) -> torch.Tensor:
        """clouds [n, FPS_INPUT, 3], the first point of each -> [n, k, 3]."""
        out = []
        for c0 in range(0, len(clouds), self.batch):
            chunk = clouds[c0:c0 + self.batch]
            b = len(chunk)
            self.X[:b].copy_(chunk)
            self.start[:b].copy_(torch.tensor(starts[c0:c0 + b]))
            self.graph.replay()
            out.append(torch.gather(self.X[:b], 1, self.sel[:b, :, None].expand(-1, -1, 3)).clone())
        return torch.cat(out)


_fps_graphs: dict = {}


def warm_up(n_dense: int) -> None:
    """Capture the graphs now: a capture must not run while another thread uses the GPU."""
    for size in (8, 16, FPS_BATCH):
        if (n_dense, size) not in _fps_graphs:
            _fps_graphs[n_dense, size] = _FPSGraph(n_dense, torch.device("cuda"), size)


@torch.no_grad()
def lift_objects_gpu(depth, K: np.ndarray, c2w: np.ndarray, masks, rng: np.random.Generator,
                     n_dense: int = 256, min_eroded: int = 30, min_points: int = 10) -> list:
    """object_geometry for all masks of a frame on the GPU -> list of dict(centroid, extent, dense) or None.
    depth [H, W] and masks [N, H, W]: arrays, or tensors already there."""
    dev = torch.device("cuda")
    N = len(masks)
    if N == 0:
        return []
    m = masks if isinstance(masks, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(masks)).to(dev)
    dep = depth if isinstance(depth, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(depth, np.float32)).to(dev)
    valid = dep > 0
    er = -torch.nn.functional.max_pool2d(-m[:, None].float(), 3, 1, 1)[:, 0] > 0.5      # 3x3 erosion
    use_er = er.flatten(1).sum(1) >= min_eroded
    m_geo = torch.where(use_er[:, None, None], er, m)
    Kt = torch.as_tensor(np.asarray(K, np.float32), device=dev)
    T = torch.as_tensor(np.asarray(c2w, np.float32), device=dev)

    def points(mm):
        """All masks' points, one mask after the other, and how many each has."""
        o, v, u = torch.nonzero(mm & valid[None], as_tuple=True)
        z = dep[v, u]
        x = (u.float() + 0.5 - Kt[0, 2]) / Kt[0, 0] * z
        y = (v.float() + 0.5 - Kt[1, 2]) / Kt[1, 1] * z
        return torch.stack([x, y, z], 1) @ T[:3, :3].T + T[:3, 3], o

    pg, og = points(m_geo)
    pd, od = points(m)
    cg, cd = torch.stack([torch.bincount(og, minlength=N), torch.bincount(od, minlength=N)])
    first = torch.stack([cg.cumsum(0) - cg, cd.cumsum(0) - cd])
    # centroid over all points; extent over at most MAX_GEO_POINTS of them, drawn at random when there are more
    centroid = torch.zeros(N, 3, device=dev).index_add_(0, og, pg) / cg.clamp_min(1)[:, None]
    n = torch.arange(MAX_GEO_POINTS, device=dev)[None].expand(N, -1)
    draw = (torch.rand(N, MAX_GEO_POINTS, device=dev, dtype=torch.float64) * cg[:, None]).long()
    k = torch.where(cg[:, None] > MAX_GEO_POINTS, draw, n)
    k = (k.minimum((cg - 1).clamp_min(0)[:, None]) + first[0][:, None]).clamp_max(max(len(pg) - 1, 0))
    extent = torch.zeros(N, 3, device=dev)
    if len(pg):
        few = (n >= cg[:, None]) & (cg[:, None] <= MAX_GEO_POINTS)
        sub = pg[k].masked_fill(few[..., None], torch.nan)
        qs = torch.nanquantile(sub, torch.tensor([0.05, 0.95], device=dev), dim=1)
        extent = qs[1] - qs[0]
    counts, dfirst = torch.stack([cg, cd]).tolist(), first[1].tolist()
    centroid, extent = centroid.cpu().numpy(), extent.cpu().numpy()
    out, pick, starts, idx = [None] * N, [], [], []
    for i in range(N):
        if counts[0][i] < min_points:
            continue
        out[i] = dict(centroid=centroid[i], extent=extent[i])
        c = counts[1][i]
        if c <= n_dense:                                # small object: resample, as fps()
            out[i]["dense"] = pd[torch.from_numpy(dfirst[i] + rng.choice(c, n_dense, replace=True)).to(dev)].cpu().numpy()
            continue
        pick.append(dfirst[i] + rng.integers(0, c, FPS_INPUT))
        starts.append(int(rng.integers(FPS_INPUT)))
        idx.append(i)
    if pick:
        size = next((b for b in (8, 16) if len(pick) <= b), FPS_BATCH)     # a small graph for few objects
        if (n_dense, size) not in _fps_graphs:
            warm_up(n_dense)
        clouds = pd[torch.from_numpy(np.stack(pick)).to(dev)]
        for i, d in zip(idx, _fps_graphs[n_dense, size](clouds, starts).cpu().numpy()):
            out[i]["dense"] = d
    return out
