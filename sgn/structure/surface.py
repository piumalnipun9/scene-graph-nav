"""One flat boundary surface of the room (a wall, the floor, the ceiling): a plane and a small 2D image on it.

Each cell of the image has a score: > 0 surface, < 0 opening (the camera saw through it), 0 not seen. Coordinates on the
surface are u (horizontal) and v (up; for floor and ceiling the second horizontal axis), from the anchor point.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label


class Surface:
    def __init__(self, sid: int, kind: str, normal: np.ndarray, anchor: np.ndarray, cell: float):
        self.id, self.kind, self.cell = sid, kind, cell
        self.anchor = np.asarray(anchor, float)         # on the plane; stays, so refitting hardly moves the cells
        self._turn(np.asarray(normal, float))
        self.score = np.zeros((0, 0), np.int8)          # [u, v]
        self.lo = np.zeros(2, np.int64)                 # integer (u, v) of cell [0, 0]
        self.sum = np.zeros(6)                          # n, x, y, xx, xy, yy of its points about the anchor (walls)
        self.seen = 0                                   # frames
        self.last = -1
        self.over = 0                                   # frames in which the camera saw over its top (walls)
        self.solid = kind != "wall"                     # walls: large and high enough to count (Structure._confirm)
        self._bounds = None

    def _turn(self, n) -> None:
        self.n = n / np.linalg.norm(n)
        if self.kind == "wall":
            self.u, self.v = np.array([-self.n[1], self.n[0], 0.0]), np.array([0, 0, 1.0])
        else:
            self.u, self.v = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])

    @property
    def d(self) -> float:
        return float(self.anchor @ self.n)

    def uv(self, p: np.ndarray) -> np.ndarray:
        q = p - self.anchor
        return np.stack([q @ self.u, q @ self.v], -1)

    def point(self, uv: np.ndarray) -> np.ndarray:
        return self.anchor + uv[..., :1] * self.u + uv[..., 1:] * self.v

    def bounds(self) -> np.ndarray:
        """[[u0, v0], [u1, v1]] of the cells that are surface (m)."""
        if self._bounds is None:
            on = self.score > 0
            a, b = np.nonzero(on.any(1))[0], np.nonzero(on.any(0))[0]
            self._bounds = np.zeros((2, 2)) if not len(a) else \
                np.array([[a[0] + self.lo[0], b[0] + self.lo[1]], [a[-1] + self.lo[0] + 1, b[-1] + self.lo[1] + 1]]) * self.cell
        return self._bounds

    @property
    def area(self) -> float:
        return float((self.score > 0).sum()) * self.cell ** 2

    def cells(self, sign: int = 1) -> np.ndarray:
        """Centres [n, 3] of the surface cells (or, with -1, of the openings)."""
        return self.point((np.argwhere(np.sign(self.score) == sign) + self.lo + 0.5) * self.cell)

    # --------------------------------------------------------------------------------------------------- update
    def fit_cells(self, lo, hi) -> None:
        """Grow so that integer cells lo..hi (inclusive) are inside."""
        if self.score.size:
            lo, hi = np.minimum(lo, self.lo), np.maximum(hi, self.lo + self.score.shape - 1)
            if (lo == self.lo).all() and (hi == self.lo + self.score.shape - 1).all():
                return
        new = np.zeros(tuple(hi - lo + 1), np.int8)
        if self.score.size:
            a = self.lo - lo
            new[a[0]:a[0] + self.score.shape[0], a[1]:a[1] + self.score.shape[1]] = self.score
        self.lo, self.score = np.asarray(lo), new

    def add(self, p: np.ndarray, cfg) -> np.ndarray:
        """Points of one frame on the surface. -> the cells they hit, as a mask of the image."""
        self._bounds = None
        c = np.floor(self.uv(p) / self.cell).astype(np.int64)
        self.fit_cells(c.min(0), c.max(0))
        hit = np.zeros(self.score.shape, bool)
        hit[tuple((c - self.lo).T)] = True
        self.score[hit] = np.minimum(self.score[hit] + cfg.hit, cfg.score_max)
        if self.kind == "wall":
            q = p[:, :2] - self.anchor[:2]
            self.sum += [len(q), *q.sum(0), (q[:, 0] ** 2).sum(), (q[:, 0] * q[:, 1]).sum(), (q[:, 1] ** 2).sum()]
            self.refit()
        return hit

    def refit(self) -> None:
        """Vertical plane through all points so far (total least squares)."""
        m, x, y, xx, xy, yy = self.sum
        c = np.array([x, y]) / m
        w, V = np.linalg.eigh(np.array([[xx, xy], [xy, yy]]) / m - np.outer(c, c))
        n = np.array([*V[:, 0], 0.0])
        n *= np.sign(n @ self.n) or 1.0
        if n @ self.n < 0.97 or w[1] < 4 * w[0]:        # too short a piece to say more than the normals did
            n = self.n
        off = np.array([*c, 0.0]) @ n                   # move the anchor along the normal onto the plane
        self.anchor = self.anchor + off * n
        dx, dy = (off * n)[:2]
        self.sum = np.array([m, x - m * dx, y - m * dy, xx - 2 * dx * x + m * dx * dx,
                             xy - dx * y - dy * x + m * dx * dy, yy - 2 * dy * y + m * dy * dy])
        self._turn(n)

    def _behind(self, i, depth, near, K, c2w, cfg):
        """For cells i [n, 2] (integer u, v): which the camera could see (nothing in front of them), and which it saw
        something behind. near: the smallest depth around each pixel (0 = unknown)."""
        R, t = c2w[:3, :3], c2w[:3, 3]
        see, thr = np.zeros(len(i), bool), np.zeros(len(i), bool)
        if (t - self.anchor) @ self.n <= 0.1:           # seen from behind or edge-on
            return see, thr
        p = self.point((i + 0.5) * self.cell)
        q = (p - t) @ R
        z = q[:, 2]
        k = np.nonzero((z > 0.05) & (z < cfg.max_range_m))[0]
        x = np.rint(q[k, 0] / z[k] * K[0, 0] + K[0, 2]).astype(int)
        y = np.rint(q[k, 1] / z[k] * K[1, 1] + K[1, 2]).astype(int)
        ok = (x >= 0) & (x < depth.shape[1]) & (y >= 0) & (y < depth.shape[0])
        k, x, y = k[ok], x[ok], y[ok]
        far = (self.anchor - (t + (p[k] - t) * (near[y, x] / z[k])[:, None])) @ self.n
        see[k], thr[k] = far > -cfg.dist_m, far > cfg.through_m
        return see, thr

    def see_through(self, depth, near, K, c2w, hit, cfg) -> None:
        """Lower the cells inside its outline that the camera saw something behind."""
        if not self.score.size:
            return
        i = np.argwhere(~hit)
        i = i[self._behind(i + self.lo, depth, near, K, c2w, cfg)[1]]
        self.score[tuple(i.T)] = np.maximum(self.score[tuple(i.T)] - cfg.miss, cfg.score_min)
        self._bounds = None

    def see_over(self, depth, near, K, c2w, cfg) -> None:
        """Did the camera look past its upper edge? It can over a cabinet, never over a wall."""
        (u0, _), (u1, top) = np.rint(self.bounds() / self.cell).astype(int)
        i = np.stack(np.meshgrid(np.arange(u0, u1), top + np.arange(2, 8), indexing="ij"), -1).reshape(-1, 2)
        see, thr = self._behind(i, depth, near, K, c2w, cfg)
        self.over += see.sum() >= 12 and thr.sum() > 0.5 * see.sum()

    def absorb(self, o: "Surface", cfg) -> None:
        """Another piece of the same wall."""
        self._bounds, self.over = None, 0               # a higher or longer outline: look at its top again
        c = np.argwhere(o.score != 0)
        if len(c):
            s = o.score[tuple(c.T)]
            k = np.floor(self.uv(o.point((c + o.lo + 0.5) * o.cell)) / self.cell).astype(np.int64)
            self.fit_cells(k.min(0), k.max(0))
            both = np.zeros(self.score.shape, np.int32)
            np.add.at(both, tuple((k - self.lo).T), s)
            self.score = np.clip(self.score + both, cfg.score_min, cfg.score_max).astype(np.int8)
        m, x, y, xx, xy, yy = o.sum
        dx, dy = (o.anchor - self.anchor)[:2]
        self.sum += [m, x + m * dx, y + m * dy, xx + 2 * dx * x + m * dx * dx,
                     xy + dx * y + dy * x + m * dx * dy, yy + 2 * dy * y + m * dy * dy]
        self.refit()
        self.seen, self.last, self.solid = self.seen + o.seen, max(self.last, o.last), self.solid or o.solid

    # --------------------------------------------------------------------------------------------------- output
    def openings(self, floor_z: float | None, min_area: float = 0.2) -> list[dict]:
        """Holes the camera saw through: {"kind": door | opening, "uv": [[u0, v0], [u1, v1]], "area"}. Doors reach the floor."""
        lab, n = label(self.score < 0)
        out = []
        for k in range(1, n + 1):
            i = np.argwhere(lab == k)
            a = len(i) * self.cell ** 2
            if a < min_area:
                continue
            b = np.stack([i.min(0) + self.lo, i.max(0) + self.lo + 1]) * self.cell
            low = self.point(b)[0, 2] - floor_z if floor_z is not None else np.inf
            w, h = b[1] - b[0]
            out.append({"kind": "door" if low < 0.25 and h > 1.5 and w > 0.5 else "opening",
                        "uv": np.round(b, 3).tolist(), "area": round(a, 2)})
        return out

    def rectangles(self) -> np.ndarray:
        """The surface cells as few rectangles: [n, 4] u0, v0, u1, v1 (m)."""
        left, out = self.score > 0, []
        for i, j in np.argwhere(left):
            if not left[i, j]:
                continue
            b = j
            while b + 1 < left.shape[1] and left[i, b + 1]:
                b += 1
            a = i
            while a + 1 < left.shape[0] and left[a + 1, j:b + 1].all():
                a += 1
            left[i:a + 1, j:b + 1] = False
            out.append([i, j, a + 1, b + 1])
        r = np.array(out, float).reshape(-1, 4)
        return (r + np.tile(self.lo, 2)) * self.cell
