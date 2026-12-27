"""The map sgn used before (kept to compare with: eval/benchmarks/maps.py). One dense voxel grid of the room, built from depth alone, so an obstacle is there whether or not it was detected.

Each cell has a score (> 0 occupied, < 0 free, 0 unknown) and an owner: the track id of the object whose mask most of
its points fell in, or -1. Per frame, cells with a depth point in them gain `hit`; cells in front of the measured
surface lose `miss`. A cell with a point in it is never lowered in the same frame.

The grid's axes are levelled: levelled = R @ world, with the sequence's up direction on +z. It grows as needed.
Memory: 3 bytes per cell (int8 score, int16 owner); 8 x 8 x 3 m at 5 cm is 4.6 MB.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label

from sgn.mapping import FREE, OCCUPIED, UNKNOWN, Grid2D, MappingConfig
from sgn.structure.structure import level_rotation

GROW = 16                                   # the grid grows in steps of this many cells
MAX_OWNER = 32767


@dataclass
class GridConfig(MappingConfig):
    hit: int = 3                    # score added to a cell with a depth point in it ...
    miss: int = 2                   # ... and taken from a cell the camera sees through
    footprint: float = 0.5          # share of a cell's width in the image that must be clear before it is lowered
    score_min: int = -4             # limits of the score: how fast a cell can change its mind
    score_max: int = 10
    device: str = "cuda"


class RoomGrid:
    def __init__(self, cfg: GridConfig, up=(0, 0, 1)):
        self.cfg, self.s = cfg, cfg.voxel_m
        self.dev = torch.device(cfg.device)
        self.R = level_rotation(up)
        self.lo = np.zeros(3, np.int64)     # integer coordinates of cell [0, 0, 0]
        self.score = torch.zeros((0, 0, 0), dtype=torch.int8, device=self.dev)
        self.owner = torch.zeros((0, 0, 0), dtype=torch.int16, device=self.dev)
        self.camera = np.zeros(3)           # world: where the camera was last
        self.cam_z: list[float] = []        # camera heights (to tell the floor from table tops)

    # ------------------------------------------------------------------------------------------------- geometry
    @property
    def shape(self) -> np.ndarray:
        return np.array(self.score.shape)

    @property
    def bytes(self) -> int:
        return self.score.numel() * 3

    def centres(self, idx: torch.Tensor) -> torch.Tensor:
        """Cell indices [n, 3] -> levelled centres."""
        return (idx + torch.as_tensor(self.lo, device=idx.device) + 0.5) * self.s

    def _fit(self, lo: np.ndarray, hi: np.ndarray) -> None:
        """Grow so that integer cells lo..hi (inclusive) are inside."""
        if self.score.numel():
            lo, hi = np.minimum(lo, self.lo), np.maximum(hi, self.lo + self.shape - 1)
            if (lo == self.lo).all() and (hi == self.lo + self.shape - 1).all():
                return
        lo = np.floor_divide(lo, GROW) * GROW
        n = (np.floor_divide(hi, GROW) + 1) * GROW - lo
        score = torch.zeros(tuple(n), dtype=torch.int8, device=self.dev)
        owner = torch.full(tuple(n), -1, dtype=torch.int16, device=self.dev)
        if self.score.numel():
            sl = tuple(slice(int(a), int(a + m)) for a, m in zip(self.lo - lo, self.shape))
            score[sl], owner[sl] = self.score, self.owner
        self.lo, self.score, self.owner = lo, score, owner

    # --------------------------------------------------------------------------------------------------- update
    @torch.no_grad()
    def integrate(self, depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, masks=None, ids=None) -> None:
        """depth [H, W] metres (0 = none); masks [n, h, w] bool at any resolution with the track id of each."""
        c, s = self.cfg, self.s
        step = max(1, int(0.5 * s * K[0, 0] / c.max_range_m))       # pixels are at most half a cell apart
        d = torch.as_tensor(np.ascontiguousarray(depth[::step, ::step]), device=self.dev).float()
        d = torch.where(torch.isfinite(d) & (d > 0), d, torch.zeros_like(d))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.R @ c2w[:3, :3], self.R @ c2w[:3, 3]
        if not np.isfinite(T).all():
            return
        self.camera = np.array(c2w[:3, 3], float)
        self.cam_z.append(float(T[2, 3]))
        rot = torch.as_tensor(T[:3, :3], device=self.dev).float()
        pos = torch.as_tensor(T[:3, 3], device=self.dev).float()

        # points -> cells
        v, u = torch.nonzero((d > 0) & (d < c.max_range_m), as_tuple=True)
        z = d[v, u]
        p = torch.stack([(u * step + 0.5 - K[0, 2]) / K[0, 0] * z, (v * step + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
        cell = torch.floor((p @ rot.T + pos) / s).long()
        if len(cell):
            half = int(c.max_extent_m / s / 2)
            first = torch.floor(pos / s).long() if not self.score.numel() else \
                torch.as_tensor(self.lo + self.shape // 2, device=self.dev)
            ok = ((cell - first).abs() < half).all(1)
            cell, v, u = cell[ok], v[ok], u[ok]
        if len(cell):
            self._fit(cell.min(0).values.cpu().numpy(), cell.max(0).values.cpu().numpy())
        if not self.score.numel():
            return
        nx, ny, nz = self.score.shape
        cell = cell - torch.as_tensor(self.lo, device=self.dev)
        flat = (cell[:, 0] * ny + cell[:, 1]) * nz + cell[:, 2]
        hit = torch.unique(flat)

        self._carve(d, step, K, T, rot, pos, hit)
        sc = self.score.view(-1)
        sc[hit] = (sc[hit] + c.hit).clamp(max=c.score_max)
        if masks is not None and len(masks):
            self._own(flat, v * step, u * step, depth.shape, masks, ids)

    def _carve(self, d, step, K, T, rot, pos, hit) -> None:
        """Lower the cells that lie in front of the measured surface over their whole footprint in the image."""
        c, s = self.cfg, self.s
        H, W = d.shape
        far = c.max_range_m
        cx, cy = K[0, 2] / step, K[1, 2] / step
        fx, fy = K[0, 0] / step, K[1, 1] / step
        corners = np.array([[(x - cx) / fx * far, (y - cy) / fy * far, far] for x in (0, W) for y in (0, H)])
        corners = np.vstack([corners @ T[:3, :3].T + T[:3, 3], T[:3, 3]])
        a = np.clip(np.floor(corners.min(0) / s).astype(int) - self.lo, 0, self.shape)
        b = np.clip(np.floor(corners.max(0) / s).astype(int) + 1 - self.lo, 0, self.shape)
        if (b <= a).any():
            return
        ax = [(torch.arange(int(a[i]), int(b[i]), device=self.dev) + int(self.lo[i]) + 0.5) * s - pos[i] for i in range(3)]
        # camera coordinates of every cell centre in the box: rot^T (x - pos), as a sum over the axes
        cam = [ax[0][:, None, None] * rot[0, j] + ax[1][None, :, None] * rot[1, j] + ax[2][None, None, :] * rot[2, j]
               for j in range(3)]
        z = cam[2]
        zs = z.clamp(min=0.05)
        u, v = cam[0] / zs * fx + cx, cam[1] / zs * fy + cy
        see = (z > 0.05) & (z < far) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx = torch.nonzero(see)
        if not len(idx):
            return
        z, u, v = z[see], u[see], v[see]
        # nearest depth over the cell's footprint: windows of 2b pixels every b pixels, b >= footprint x its size
        inf = torch.where(d > 0, d, torch.full_like(d, float("inf")))[None, None]
        level = torch.ceil(torch.log2((c.footprint * fx * s / z).clamp(min=1.0))).long().clamp(max=6)
        near = torch.full_like(z, float("inf"))
        for l in torch.unique(level).tolist():
            m = level == l
            w = 2 ** l
            low = -F.max_pool2d(-inf, 2 * w, w, padding=w // 2, ceil_mode=True)[0, 0] if l else inf[0, 0]
            vi = (v[m] / w).long().clamp(max=low.shape[0] - 1)
            ui = (u[m] / w).long().clamp(max=low.shape[1] - 1)
            near[m] = low[vi, ui]
        free = torch.isfinite(near) & (z + 0.5 * s < near)
        idx = idx[free] + torch.as_tensor(a, device=self.dev)
        _, ny, nz = self.score.shape
        flat = (idx[:, 0] * ny + idx[:, 1]) * nz + idx[:, 2]
        flat = flat[~torch.isin(flat, hit)]
        sc = self.score.view(-1)
        new = (sc[flat] - c.miss).clamp(min=c.score_min)
        sc[flat] = new
        self.owner.view(-1)[flat[new <= 0]] = -1

    def _own(self, flat, v, u, hw, masks, ids) -> None:
        """Each hit cell goes to the object with most of its points; background points never take an owner away."""
        keep = [k for k, t in enumerate(ids) if 0 <= int(t) <= MAX_OWNER]
        if not keep or not len(flat):
            return
        m = torch.as_tensor(np.ascontiguousarray(np.asarray(masks)[keep]), device=self.dev).bool()
        vm, um = v * m.shape[1] // hw[0], u * m.shape[2] // hw[1]
        at = m[:, vm, um]                                                   # [k, n points]
        small = torch.argsort(m.flatten(1).sum(1), descending=True)         # where masks overlap the smaller one wins
        lab = torch.zeros(len(flat), dtype=torch.long, device=self.dev)     # 0 = background
        for k in small.tolist():
            lab[at[k]] = k + 1
        n = len(keep) + 1
        pair, cnt = torch.unique(flat * n + lab, return_counts=True)
        order = torch.argsort(cnt, stable=True)
        cells, which = pair[order] // n, pair[order] % n
        uc, inv = torch.unique(cells, return_inverse=True)
        rank = torch.zeros(len(uc), dtype=torch.long, device=self.dev)
        rank.scatter_reduce_(0, inv, torch.arange(len(order), device=self.dev), "amax", include_self=False)
        best = which[rank]
        tid = torch.tensor([-1] + [int(ids[k]) for k in keep], dtype=torch.int16, device=self.dev)
        self.owner.view(-1)[uc[best > 0]] = tid[best[best > 0]]

    # -------------------------------------------------------------------------------------------------- objects
    @torch.no_grad()
    def relabel(self, new_id: dict[int, int]) -> None:
        """Owner ids that changed: merged tracks -> the track that absorbed them, deleted tracks -> -1."""
        if not new_id or not self.owner.numel():
            return
        lut = torch.arange(-1, max(int(self.owner.max()), *new_id) + 1, dtype=torch.int16, device=self.dev)
        for a, b in new_id.items():
            lut[a + 1] = b
        self.owner = lut[self.owner.long() + 1]

    @torch.no_grad()
    def forget_object(self, tid: int, keep: np.ndarray | None = None, radius: float = 0.0) -> int:
        """An object is no longer where it was: its cells become unknown (not free: nobody has looked there yet),
        except those within `radius` of the points `keep` (world), its present shape. -> number of cells cleared."""
        idx = torch.nonzero(self.owner == tid)
        if len(idx) and keep is not None and len(keep):
            P = torch.as_tensor(np.asarray(keep) @ self.R.T, device=self.dev).float()
            idx = idx[torch.cdist(self.centres(idx).float(), P).min(1).values > radius]
        i, j, k = idx.unbind(1)
        self.score[i, j, k], self.owner[i, j, k] = 0, -1
        return len(idx)

    # ------------------------------------------------------------------------------------------------------- 2D
    def floor_height(self) -> float:
        """Levelled z of the floor: the lowest layer, well below the camera, with a large share of occupied cells."""
        if self.cfg.floor_z is not None:
            return float(self.cfg.floor_z)
        n = (self.score > 0).sum((0, 1)).cpu().numpy().astype(float)
        z = (np.arange(len(n)) + self.lo[2] + 0.5) * self.s
        n[z > np.median(self.cam_z) - 0.2] = 0
        if n.max() == 0:
            raise ValueError("no floor in the map yet: set floor_z in configs/mapping.yaml")
        i = int(np.nonzero(n >= 0.4 * n.max())[0][0])
        while i + 1 < len(n) and n[i + 1] > n[i]:               # up to the peak
            i += 1
        return float(z[i])

    def flatten(self) -> Grid2D:
        """Obstacles: an occupied cell between min_height and max_height above the floor. Free: no obstacle, and the
        floor or the space just above it was seen. Everything else is unknown."""
        c, s = self.cfg, self.s
        fz = self.floor_height()
        h = (torch.arange(self.score.shape[2], device=self.dev) + int(self.lo[2]) + 0.5) * s - fz
        band = (h > c.min_height_m - 0.01) & (h < c.max_height_m)
        occ = self.score[:, :, band] > 0
        obstacle = occ.any(2)
        floor = (self.score[:, :, h.abs() < 1.5 * s] > 0).any(2)
        above = (self.score[:, :, (h > c.min_height_m - 0.01) & (h < c.min_height_m + 2 * s)] < 0)
        clear = above.all(2) if above.shape[2] else torch.zeros_like(floor)
        state = torch.full(obstacle.shape, UNKNOWN, dtype=torch.int8, device=self.dev)
        state[floor | clear] = FREE
        state[obstacle] = OCCUPIED
        own = torch.where(occ, self.owner[:, :, band], torch.full_like(self.owner[:, :, band], -1)).amax(2)
        return Grid2D(state.cpu().numpy(), own.int().cpu().numpy(), self.lo[:2] * s, s, fz, self.R)


@dataclass
class RoomMap:
    grid: Grid2D                    # the 2D map; its cell [ix, iy] is the column [ix, iy, :] of the 3D one
    score: np.ndarray               # [nx, ny, nz] int8: > 0 occupied, < 0 free, 0 unknown
    owner: np.ndarray               # [nx, ny, nz] int16: track id, -1 = none
    lo: np.ndarray                  # [3] integer coordinates of cell [0, 0, 0]; its corner is lo * resolution (levelled)
    camera: np.ndarray              # [3] world: where the camera was last

    @classmethod
    def of(cls, g) -> "RoomMap":
        """g: RoomGrid. Raises ValueError while there is no floor in the map."""
        return cls(g.flatten(), g.score.cpu().numpy(), g.owner.cpu().numpy(), g.lo.copy(), g.camera)

    def object_cells(self, tid: int) -> np.ndarray:
        """[n, 3] occupied cells of a track above the floor (the floor cells it stands on can carry its id), without the
        specks its masks left on other things: connected pieces under a fifth of the largest one."""
        piece, n = label((self.owner == tid) & (self.score > 0), np.ones((3, 3, 3)))
        size = np.bincount(piece.ravel(), minlength=n + 1)
        size[0] = 0
        c = np.argwhere((size >= 0.2 * max(size.max(), 1))[piece])
        z = (c[:, 2] + self.lo[2] + 0.5) * self.grid.resolution - self.grid.floor_z
        return c[z > 1.5 * self.grid.resolution] if (z > 1.5 * self.grid.resolution).any() else c

    def blocked(self, k: int, tid: int) -> np.ndarray:
        """2D mask: what stands at height layer k, except track tid."""
        return (self.score[:, :, k] > 0) & (self.owner[:, :, k] != tid)


class GridStage:
    """The grid follows the tracker: cells of merged, deleted and moved objects."""

    def __init__(self, cfg: GridConfig, up=(0, 0, 1)):
        self.cfg, self.grid = cfg, RoomGrid(cfg, up)
        self.vox: dict[int, object] = {}            # track id -> the voxel model it had last frame
        self.ms: list[float] = []
        self.n_cleared = 0

    def step(self, depth, K, c2w, masks, ids, mem) -> None:
        t = time.perf_counter()
        self._follow(mem)
        self.grid.integrate(depth, K, c2w, masks, [mem.resolve(int(i)) for i in ids])
        if self.grid.dev.type == "cuda":
            torch.cuda.synchronize(self.grid.dev)
        self.ms.append(1000 * (time.perf_counter() - t))

    def _follow(self, mem) -> None:
        """Bring the owners in line with the tracker's memory: merged, deleted and moved objects."""
        now = {n.tid: n for n in mem.nodes}
        gone = {}
        for t in self.vox:
            if t not in now:
                r = mem.resolve(t)
                gone[t] = r if r in now else -1
        self.grid.relabel(gone)
        for t, n in now.items():
            if t in self.vox and self.vox[t] is not n.vox:
                self.n_cleared += self.grid.forget_object(t, n.V, 1.5 * max(float(n.vox.s), self.cfg.voxel_m))
        self.vox = {t: n.vox for t, n in now.items()}
