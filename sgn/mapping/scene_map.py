"""The room without a voxel grid: a thin 2D floor image, the room's flat surfaces, and adaptive voxels for all else.

  floor image     cell = the floor there was seen (free unless something stands on it)
  walls           the structure stage's surfaces
  objects         the tracker's adaptive voxels, as they are now, without those the camera has seen through since (left
                  behind when an object was moved); objects the tracker holds for gone are not in the map
  leftovers       adaptive voxels, one set per 1 m tile of floor, for depth points at the robot's height that no wall and
                  no object accounts for: things the detector missed, or parts of an object its voxels do not reach

A leftover disappears when the camera sees through its place, or when an object or a wall takes it over.
Everything is in the structure stage's levelled frame.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, minimum_filter

from ..structure.structure import DS
from ..tracking.geometry.voxels import AdaptiveVoxels
from .config import MappingConfig
from .grid2d import FREE, OCCUPIED, UNKNOWN, Grid2D

HIDE = 3                            # an object's voxel is out of the map after being seen through this often
WALL, LEFTOVER = -2, -1             # owners of what is not a tracked object
DORMANT = 2                         # sgn.tracking.memory


def squares(xy: np.ndarray, size: np.ndarray, res: float) -> tuple[np.ndarray, np.ndarray]:
    """Integer cells [m, 2] whose centre lies in the squares of side `size` around xy, the point's own cell always; and
    the square each cell comes from."""
    own = np.floor(xy / res).astype(np.int64)
    half = np.asarray(size, float).reshape(-1, 1) / 2
    lo = np.minimum(np.ceil((xy - half) / res - 0.5).astype(np.int64), own)
    hi = np.maximum(np.floor((xy + half) / res - 0.5).astype(np.int64), own)
    if not len(xy):
        return np.zeros((0, 2), np.int64), np.zeros(0, np.int64)
    k = int((hi - lo).max()) + 1
    off = np.stack(np.meshgrid(np.arange(k), np.arange(k), indexing="ij"), -1).reshape(-1, 2)
    c = lo[:, None] + off[None]
    ok = (c <= hi[:, None]).all(-1)
    return c[ok], np.nonzero(ok)[0]


@dataclass
class SceneMap:
    """A finished or current map as plain arrays: what the planner takes, and what room_map.npz holds."""
    grid: Grid2D
    points: np.ndarray              # [n, 3] levelled: voxels of objects and leftovers, and wall cells
    size: np.ndarray                # [n] their cell sizes (m)
    owner: np.ndarray               # [n] track id | WALL | LEFTOVER
    camera: np.ndarray              # [3] world: where the camera was last

    def _cells(self, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = self.grid
        c, i = squares(self.points[m, :2] - g.origin, self.size[m], g.resolution)
        ok = ((c >= 0) & (c < g.state.shape)).all(1)
        return c[ok], np.nonzero(m)[0][i[ok]]

    def object_cells(self, tid: int) -> np.ndarray:
        """[n, 3] cells of a track: x, y in the 2D map, z in steps of its resolution above the floor. Without those on
        the floor itself, if it has others."""
        g = self.grid
        c, i = self._cells(self.owner == tid)
        z = np.floor((self.points[i, 2] - g.floor_z) / g.resolution).astype(int)
        c = np.unique(np.column_stack([c, z]), axis=0)
        return c[c[:, 2] >= 1] if (c[:, 2] >= 1).any() else c

    def blocked(self, k: int, tid: int) -> np.ndarray:
        """2D mask: what stands at height step k, except track tid."""
        g = self.grid
        z = g.floor_z + (k + 0.5) * g.resolution
        m = (np.abs(self.points[:, 2] - z) <= np.maximum(self.size, g.resolution) / 2) & (self.owner != tid)
        out = np.zeros(g.state.shape, bool)
        out[tuple(self._cells(m)[0].T)] = True
        return out

    def save(self, path) -> None:
        g = self.grid
        np.savez_compressed(path, points=self.points.astype(np.float32), size=self.size.astype(np.float32), owner=self.owner,
                            camera=self.camera, resolution=g.resolution, R=g.R, state2d=g.state, owner2d=g.owner,
                            origin2d=g.origin, floor_z=g.floor_z)

    @classmethod
    def load(cls, path) -> "SceneMap":
        z = np.load(path)
        return cls(Grid2D(z["state2d"], z["owner2d"], z["origin2d"], float(z["resolution"]), float(z["floor_z"]), z["R"]),
                   z["points"], z["size"], z["owner"], z["camera"])


class SceneMapper:
    def __init__(self, cfg: MappingConfig, structure):
        """structure: sgn.structure.Structure, stepped on the same frame before this."""
        self.cfg, self.st, self.res = cfg, structure, cfg.voxel_m
        self.lo = np.zeros(2, np.int64)
        self.seen = np.zeros((0, 0), bool)              # floor image
        self.left: dict[tuple, AdaptiveVoxels] = {}     # leftovers per tile
        self.through: dict[int, tuple] = {}             # track -> (cell size, {voxel: times seen through})
        self.nodes: list = []                           # the tracker's nodes, as of the last frame
        self.camera = np.zeros(3)
        self.ms: list[float] = []

    # --------------------------------------------------------------------------------------------------- update
    def step(self, K, c2w, masks, ids, mem) -> None:
        """masks [n, h, w] at any resolution, ids: their tracks. Depth comes from the structure stage's last frame."""
        t = time.perf_counter()
        self._step(K, c2w, masks, ids, mem)
        self.ms.append(1000 * (time.perf_counter() - t))

    def _step(self, K, c2w, masks, ids, mem) -> None:
        c, floor = self.cfg, self._floor()
        self.nodes, self.camera = mem.nodes, np.array(c2w[:3, 3], float)
        if floor is None or self.st.view is None:
            return
        P, valid, z, T = self.st.view
        near = valid & (z < c.max_range_m)
        if not near.any():
            return
        half, x, y = c.max_extent_m / 2, P[..., 0], P[..., 1]
        near &= (np.abs(x - T[0, 3]) < half) & (np.abs(y - T[1, 3]) < half)
        xy = np.vstack([np.column_stack([x[near], y[near]]), T[None, :2, 3]])
        a, b = np.floor(xy.min(0) / self.res).astype(int), np.floor(xy.max(0) / self.res).astype(int)
        self._fit(a, b)
        self._see_floor(a, b, P, z, K, T, floor)

        h = P[..., 2] - floor
        v, u = np.nonzero(near & (h > c.min_height_m) & (h < c.max_height_m))
        p = P[v, u]
        cell = tuple((np.floor(p[:, :2] / self.res).astype(np.int64) - self.lo).T)
        known = self._mask(*self._wall_lines(), wide=True)[cell]
        for i, m in self.st.regions.items():
            known |= m[v, u]
        if masks is not None and len(masks) and len(p):
            m = np.asarray(masks)
            mv = np.minimum((v * DS + DS // 2) * m.shape[1] // (z.shape[0] * DS), m.shape[1] - 1)
            mu = np.minimum((u * DS + DS // 2) * m.shape[2] // (z.shape[1] * DS), m.shape[2] - 1)
            now = {mem.resolve(int(i)) for i in ids}
            known |= m[:, mv, mu].any(0) & self._mask(*self._objects([n for n in mem.nodes if n.tid in now], floor)[:2])[cell]
        img = np.zeros(z.shape, bool)
        img[v, u] = known
        front = minimum_filter(np.where(z > 0, z, 0), 3)        # 0 = something near it was not measured
        self._recheck(z, front, img, K, T)
        self._see_through(z, front, K, T)
        self._add(p[~known])

    def _floor(self) -> float | None:
        return self.cfg.floor_z if self.cfg.floor_z is not None else self.st.floor_z

    def _fit(self, a, b) -> None:
        if self.seen.size:
            a, b = np.minimum(a, self.lo), np.maximum(b, self.lo + self.seen.shape - 1)
            if (a == self.lo).all() and (b == self.lo + self.seen.shape - 1).all():
                return
        new = np.zeros(tuple(b - a + 1), bool)
        if self.seen.size:
            o = self.lo - a
            new[o[0]:o[0] + self.seen.shape[0], o[1]:o[1] + self.seen.shape[1]] = self.seen
        self.lo, self.seen = np.asarray(a), new

    def _pixels(self, p, K, T, shape):
        """Levelled points -> (index of those in the image, row, column at 1/DS resolution, camera z of all)."""
        q = (p - T[:3, 3]) @ T[:3, :3]
        z = q[:, 2]
        i = np.nonzero((z > 0.05) & (z < self.cfg.max_range_m))[0]
        x = np.floor((q[i, 0] / z[i] * K[0, 0] + K[0, 2]) / DS).astype(int)
        y = np.floor((q[i, 1] / z[i] * K[1, 1] + K[1, 2]) / DS).astype(int)
        ok = (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0])
        return i[ok], y[ok], x[ok], z

    def _see_floor(self, a, b, P, depth, K, T, floor) -> None:
        """Floor cells whose pixel measures the floor (not something in front of it, nor a hole)."""
        up = T[2, 3] - floor
        if up < 0.05:
            return
        c = np.stack(np.meshgrid(np.arange(a[0], b[0] + 1), np.arange(a[1], b[1] + 1), indexing="ij"), -1).reshape(-1, 2)
        i, y, x, z = self._pixels(np.column_stack([(c + 0.5) * self.res, np.full(len(c), floor)]), K, T, depth.shape)
        q = P[y, x] - T[:3, 3]                          # the measured point: on the floor, and not short of the cell,
        h = q[:, 2] + up                                # which would then be behind a wall's foot
        short = np.linalg.norm((c[i] + 0.5) * self.res - T[:2, 3], axis=1) - np.linalg.norm(q[:, :2], axis=1)
        i = i[(depth[y, x] > 0) & (h < 0.05) & (h > -0.15) & (short < 0.8 * self.res)]
        self.seen[tuple((c[i] - self.lo).T)] = True

    def _mask(self, p, size, wide=False) -> np.ndarray:
        """2D mask of the squares of the points; wide: and one cell around them."""
        out = np.zeros(self.seen.shape, bool)
        c = squares(p[:, :2], size, self.res)[0] - self.lo
        out[tuple(c[((c >= 0) & (c < out.shape)).all(1)].T)] = True
        return binary_dilation(out, np.ones((3, 3), bool)) if wide else out

    def _recheck(self, depth, front, known, K, T) -> None:
        """Leftovers the camera sees through, or that a wall or an object accounts for now, fade within 4 frames."""
        reach = self.cfg.max_range_m + 1
        t = [(k, v) for k, v in self.left.items() if np.abs(np.array(k) + 0.5 - T[:2, 3]).max() < reach and len(v.cnt)]
        if not t:
            return
        p, s = np.concatenate([v.means for _, v in t]), np.concatenate([np.full(len(v.cnt), v.s) for _, v in t])
        i, y, x, z = self._pixels(p, K, T, depth.shape)
        fade = np.zeros(len(p), bool)
        fade[i] = (z[i] * 1.01 + s[i] / 2 + 0.02 < front[y, x]) | (known[y, x] & (np.abs(depth[y, x] - z[i]) < s[i] / 2 + 0.05))
        n = 0
        for k, v in t:
            m = fade[n:n + len(v.cnt)]
            n += len(m)
            if m.any():
                f = np.where(m, np.minimum(v.cnt, 8) / 2 / v.cnt, 1.0)
                cnt = v.cnt * f
                keep = cnt >= 1
                v.keys, v.cnt, v.sum = v.keys[keep], cnt[keep], (v.sum * f[:, None])[keep]
                if not len(v.cnt):
                    del self.left[k]

    def _see_through(self, depth, front, K, T) -> None:
        """Count how often each voxel of an object was seen through; a measurement at its place starts the count afresh."""
        live = {n.tid: n for n in self.nodes if getattr(n, "state", 1) != DORMANT and len(n.V)}
        self.through = {t: v for t, v in self.through.items() if t in live and v[0] == live[t].vox.s}
        if not live:
            return
        n = list(live.values())
        k = np.array([len(x.V) for x in n])
        s = np.repeat([float(x.vox.s) for x in n], k)
        i, y, x, z = self._pixels(np.concatenate([a.V for a in n]) @ self.st.R.T, K, T, depth.shape)
        gone = z[i] * 1.01 + s[i] / 2 + 0.02 < front[y, x]
        there = ~gone & (np.abs(depth[y, x] - z[i]) < s[i] / 2 + 0.02 + 0.01 * z[i])
        who, first = np.repeat(np.arange(len(n)), k)[i], np.cumsum(k) - k
        for j in np.unique(who[gone | (there & np.isin(who, [q for q, a in enumerate(n) if a.tid in self.through]))]).tolist():
            a, m = n[j], who == j
            count = self.through.setdefault(a.tid, (a.vox.s, {}))[1]
            key = a.vox.keys
            for q in map(tuple, key[i[m & gone] - first[j]].tolist()):
                count[q] = min(count.get(q, 0) + 1, HIDE)
            for q in map(tuple, key[i[m & there] - first[j]].tolist()) if count else ():
                count.pop(q, None)

    def _shown(self, n) -> np.ndarray:
        """bool per voxel of a node: not seen through."""
        s, count = self.through.get(n.tid, (None, {}))
        if not count or s != n.vox.s:
            return np.ones(len(n.V), bool)
        return np.array([count.get(q, 0) < HIDE for q in map(tuple, n.vox.keys.tolist())])

    def _add(self, p) -> None:
        if not len(p):
            return
        t, inv = np.unique(np.floor(p[:, :2]).astype(int), axis=0, return_inverse=True)
        inv = inv.ravel()
        for j, k in enumerate(map(tuple, t.tolist())):
            if k not in self.left:
                self.left[k] = AdaptiveVoxels(self.cfg.leftover_cells, self.res)
            self.left[k].add(p[inv == j])

    # --------------------------------------------------------------------------------------------------- output
    def _wall_points(self):
        w = [(s.cells(), s.cell) for s in self.st.surfaces.values() if s.kind == "wall"]
        if not w:
            return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
        n = [len(p) for p, _ in w]
        return np.concatenate([p for p, _ in w]), np.repeat([c for _, c in w], n), np.full(sum(n), WALL)

    def _wall_lines(self):
        """Points along the foot of every wall, where it is surface at any height."""
        p = [np.zeros((0, 3))]
        for s in self.st.surfaces.values():
            if s.kind == "wall":
                u = (np.nonzero((s.score > 0).any(1))[0] + s.lo[0] + 0.5) * s.cell
                p.append(s.point(np.column_stack([u, np.zeros(len(u))])))
        p = np.concatenate(p)
        return p, np.full(len(p), self.res)

    def _objects(self, nodes, floor):
        """Voxels of tracked objects at the robot's height."""
        p, s, o = self._voxels(nodes)
        h = p[:, 2] - floor
        m = (h > self.cfg.min_height_m) & (h < self.cfg.max_height_m)
        return p[m], s[m], o[m]

    def _voxels(self, nodes):
        n = [(x, x.V[self._shown(x)]) for x in nodes]
        n = [(x, v) for x, v in n if len(v)]
        if not n:
            return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
        k = [len(v) for _, v in n]
        return np.concatenate([v for _, v in n]) @ self.st.R.T, np.repeat([min(float(x.vox.s), self.cfg.object_voxel_m) for x, _ in n], k), \
            np.repeat([x.tid for x, _ in n], k)

    def map(self) -> SceneMap:
        """Raises ValueError while no floor has been found."""
        c, r, floor = self.cfg, self.res, self._floor()
        if floor is None or not self.seen.size:
            raise ValueError("no floor in the map yet: set floor_z in configs/mapping.yaml")
        parts = [self._voxels([n for n in self.nodes if getattr(n, "state", 1) != DORMANT]), self._wall_points()]
        for v in self.left.values():
            m = v.cnt >= 2
            parts.append((v.means[m], np.full(m.sum(), v.s), np.full(m.sum(), LEFTOVER)))
        p, s, o = (np.concatenate(x) for x in zip(*parts))
        lo, hi = self.lo, self.lo + self.seen.shape
        if len(p):
            lo = np.minimum(lo, np.floor((p[:, :2] - s[:, None]).min(0) / r).astype(int))
            hi = np.maximum(hi, np.floor((p[:, :2] + s[:, None]).max(0) / r).astype(int) + 1)
        state, owner = np.full(tuple(hi - lo), UNKNOWN, np.int8), np.full(tuple(hi - lo), -1, np.int32)
        a = self.lo - lo
        seen = binary_closing(np.pad(self.seen, 1), np.ones((3, 3), bool))[1:-1, 1:-1]      # gaps of a cell or two far away
        state[a[0]:a[0] + seen.shape[0], a[1]:a[1] + seen.shape[1]][seen] = FREE
        h = p[:, 2] - floor
        m = (h > c.min_height_m) & (h < c.max_height_m)
        cell, i = squares(p[m, :2] - lo * r, s[m], r)
        state[tuple(cell.T)] = OCCUPIED
        np.maximum.at(owner, tuple(cell.T), np.maximum(o[m][i], -1))
        return SceneMap(Grid2D(state, owner, lo * r, r, float(floor), self.st.R), p, s, o, self.camera)

    def bytes(self) -> dict:
        """What the map itself takes, by part (the tracker needs the objects' voxels anyway)."""
        vox = lambda v: v.keys.nbytes + v.cnt.nbytes + v.sum.nbytes
        return {"floor": self.seen.nbytes, "surfaces": sum(s.score.nbytes for s in self.st.surfaces.values()),
                "leftovers": sum(vox(v) for v in self.left.values()),
                "objects": sum(vox(n.vox) for n in self.nodes if hasattr(n.vox, "cnt"))}

    def save(self, out: Path) -> dict:
        """room_map.npz (SceneMap), room_map.png -> numbers for the summary."""
        from PIL import Image
        b = self.bytes()
        info = {"mapping_ms_median": round(float(np.median(self.ms)), 1) if self.ms else None,
                "map_kb": round(sum(v for k, v in b.items() if k != "objects") / 1e3), "map_leftover_voxels": sum(len(v.cnt) for v in self.left.values())}
        try:
            m = self.map()
        except ValueError as e:
            print(f"mapping: {e}", flush=True)
            return info
        m.save(Path(out) / "room_map.npz")
        im = Image.fromarray(m.grid.image())
        im.resize((im.width * 4, im.height * 4), Image.NEAREST).save(Path(out) / "room_map.png")
        return {**info, "map_free_m2": round(float((m.grid.state == FREE).sum()) * self.res ** 2, 1), "floor_z": round(m.grid.floor_z, 3)}
