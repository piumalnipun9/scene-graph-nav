"""The room's boundary from depth: floor, ceiling and walls as flat surfaces with outlines and openings.

Object detectors drop walls and floors, but the relations need them ("picture mounted on wall") and so does the map. Both
use the surfaces found here. Per frame, on a depth image at 1/4 resolution without the pixels object masks cover:

  1. floor and ceiling: up / down facing points at the floor / ceiling height (the lowest / highest such points seen)
  2. vertical points join the wall whose plane they lie on; those left over are searched for new planes, at any angle
  3. cells with a point in them gain score; cells inside a wall's outline that the camera sees through lose it (openings)
  4. two pieces of one wall become one (ids: resolve()); a wall counts once it is large and high enough

Everything is computed in a levelled frame (the sequence's up direction on +z); points and exports are in the world frame.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .config import StructureConfig
from .ids import CEILING, FLOOR, WALL0
from .points import normals, world_grid
from .surface import Surface

DS = 4                      # structure masks at 1/4 resolution
FORGET = 20                 # frames after which a piece too small to be a wall is forgotten


def level_rotation(up) -> np.ndarray:
    """The smallest rotation taking the unit vector `up` to +z."""
    a = np.asarray(up, float) / np.linalg.norm(up)
    v, c = np.cross(a, [0, 0, 1.0]), a[2]
    if c < -0.999999:
        return np.diag([1.0, -1.0, -1.0])
    S = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + S + S @ S / (1 + c)


class Structure:
    def __init__(self, cfg: StructureConfig | None = None, up=(0, 0, 1), floor_z: float | None = None,
                 ceil_z: float | None = None):
        self.cfg, self.R = cfg or StructureConfig(), level_rotation(up)
        self.floor_z, self.ceil_z = floor_z, ceil_z
        self._fixed = (floor_z is not None, ceil_z is not None)
        self._up, self._down = [], []
        self.level: dict[int, Surface] = {}             # floor, ceiling
        self.walls: dict[int, Surface] = {}             # all pieces; .solid ones count
        self.alias: dict[int, int] = {}
        self.regions: dict[int, np.ndarray] = {}        # last frame: {id: mask at 1/DS resolution}
        self.view = None                                # last frame: levelled points, valid, depth (1/DS), camera pose
        self.fi, self.next = 0, WALL0
        self.ms: list[float] = []

    def resolve(self, i: int) -> int:
        """The id a surface has now (pieces of one wall are joined)."""
        while i in self.alias:
            i = self.alias[i]
        return i

    @property
    def surfaces(self) -> dict[int, Surface]:
        return {**self.level, **{i: w for i, w in self.walls.items() if w.solid}}

    def points(self, i: int) -> np.ndarray:
        """World points of a surface, one per cell (for the relations' 3D cues)."""
        return self.surfaces[self.resolve(i)].cells() @ self.R

    # ---------------------------------------------------------------------------------------------------- frame
    def step(self, record) -> dict:
        """One perception FrameRecord (full-resolution depth and object masks)."""
        m = record.masks
        covered = m.any(0) if m is not None and len(m) else None
        return self.frame(record.depth, record.frame.K, record.frame.c2w, covered)

    def frame(self, depth, K, c2w, covered: np.ndarray | None = None) -> dict:
        """-> {surface id: bool mask at 1/DS resolution}. covered: pixels object masks own (full resolution)."""
        t0 = time.perf_counter()
        c = self.cfg
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.R @ c2w[:3, :3], self.R @ c2w[:3, 3]
        depth = np.where(np.isfinite(depth), depth, 0)
        P, valid = world_grid(depth, K, T, DS)
        N, ok = normals(P, valid, T[:3, 3])
        z = depth[DS // 2::DS, DS // 2::DS]
        ok &= z < c.max_range_m
        self.view = (P, valid, z, T)
        self._heights(P, N, ok)
        if covered is not None:
            ok &= ~covered[DS // 2::DS, DS // 2::DS][:ok.shape[0], :ok.shape[1]]
        out = {}
        for sid, kind, h, s, tol in ((FLOOR, "floor", self.floor_z, 1, 0.05), (CEILING, "ceiling", self.ceil_z, -1, 0.08)):
            if h is None:
                continue
            m = ok & (N[..., 2] * s > 0.9) & (np.abs(P[..., 2] - h) < tol)
            if m.any():
                f = self.level.setdefault(sid, Surface(sid, kind, [0, 0, s], [0, 0, h], c.cell_m))
                f.anchor = np.array([0, 0, h], float)
                f.add(P[m], c)
                f.seen, f.last = f.seen + 1, self.fi
                out[sid] = m
        vert = ok & (np.abs(N[..., 2]) < 0.15)
        if self.floor_z is not None:
            vert &= P[..., 2] > self.floor_z + 0.05
        if self.ceil_z is not None:
            vert &= P[..., 2] < self.ceil_z - 0.05
        out.update(self._walls(P, N, z, vert, depth, K, T))
        self.fi += 1
        self.regions = {i: m for i, m in out.items() if i < WALL0 or self.walls[i].solid}
        self.ms.append(1000 * (time.perf_counter() - t0))
        return self.regions

    def _heights(self, P, n, ok) -> None:
        rng = np.random.default_rng(len(self._up))
        for lst, m in ((self._up, ok & (n[..., 2] > 0.9)), (self._down, ok & (n[..., 2] < -0.9))):
            z = P[m, 2]
            lst.append(z[rng.choice(len(z), min(len(z), 500), replace=False)] if len(z) else z)
        up, down = np.concatenate(self._up), np.concatenate(self._down)
        if not self._fixed[0] and len(up) > 50:
            self.floor_z = float(np.percentile(up, 2))
        if not self._fixed[1] and len(down) > 50:
            self.ceil_z = float(np.percentile(down, 98))

    # ---------------------------------------------------------------------------------------------------- walls
    def _walls(self, P, N, z, vert, depth, K, T) -> dict:
        import cv2
        c = self.cfg
        ys, xs = np.nonzero(vert)
        p, n = P[ys, xs], N[ys, xs] * [1, 1, 0]
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        tol = np.maximum(c.dist_m, c.dist_rel * z[ys, xs])
        who = np.full(len(p), -1)
        near_by = [w for w in self.walls.values() if self._in_view(w, T)]
        if len(p) and near_by:
            A = np.array([w.n for w in near_by], np.float32)
            U = np.array([w.u for w in near_by], np.float32)
            b = np.array([w.bounds()[:, 0] for w in near_by])
            q, m = p.astype(np.float32), n.astype(np.float32)
            off = np.abs(q @ A.T - np.array([w.d for w in near_by], np.float32))
            u = q @ U.T - np.array([w.anchor @ w.u for w in near_by], np.float32)
            off[(m @ A.T < np.cos(np.radians(c.angle_deg))) | (u < b[:, 0] - c.gap_m) | (u > b[:, 1] + c.gap_m)] = np.inf
            k = off.argmin(1)
            on = off[np.arange(len(p)), k] < tol
            who[on] = np.array([w.id for w in near_by])[k[on]]
        self._new(p, n, tol, who)
        out, hits = {}, {}
        for i in np.unique(who[who >= 0]).tolist():
            m = who == i
            w = self.walls[i]
            hits[i] = w.add(p[m], c)
            w.seen, w.last = w.seen + 1, self.fi
            out[i] = np.zeros(vert.shape, bool)
            out[i][ys[m], xs[m]] = True
        near = cv2.erode(depth.astype(np.float32), np.ones((5, 5), np.uint8))        # 0 where a neighbour has no depth
        for w in near_by:
            if w.solid:
                w.see_through(depth, near, K, T, hits.get(w.id, np.zeros(w.score.shape, bool)), c)
            if w.last == self.fi and w.area > c.min_area_m2 and not self._tall(w):
                w.see_over(depth, near, K, T, c)
        for a, b in self._joined():
            if b in out:
                out[a] = out.get(a, np.zeros(vert.shape, bool)) | out.pop(b)
        for i, w in list(self.walls.items()):
            if w.last == self.fi:
                self._confirm(w)
            elif not w.solid and self.fi - w.last > FORGET:
                del self.walls[i]
        return out

    def _in_view(self, w, T) -> bool:
        """Can the camera see the front of this wall, going by the wall's box?"""
        if (T[:3, 3] - w.anchor) @ w.n <= 0.05:
            return False
        b = w.bounds()
        q = (w.point(np.array([[b[i, 0], b[j, 1]] for i in (0, 1) for j in (0, 1)])) - T[:3, 3]) @ T[:3, :3]
        return bool(q[:, 2].max() > 0)

    def _new(self, p, n, tol, who) -> None:
        """Search the points of no wall for new vertical planes: the commonest direction, then the commonest offset."""
        c = self.cfg
        left = who < 0
        az = np.degrees(np.arctan2(n[:, 1], n[:, 0]))
        for _ in range(12):
            if left.sum() < c.min_px:
                return
            h = np.bincount(((az[left] + 180) // 5).astype(int) % 72, minlength=72)
            k = int((h + np.roll(h, 1) + np.roll(h, -1)).argmax())
            a = np.radians(k * 5 - 180 + 2.5)
            m = left & (n @ [np.cos(a), np.sin(a), 0] > np.cos(np.radians(10)))
            if m.sum() < c.min_px:
                return
            d = n[m].mean(0)
            d /= np.linalg.norm(d)
            off = p[m] @ d
            b = np.floor(off / c.dist_m).astype(int)
            cnt = np.bincount(b - b.min())
            two = cnt + np.append(cnt[1:], 0)
            j = int(two.argmax())
            on = np.nonzero(m)[0][(b - b.min() == j) | (b - b.min() == j + 1)]
            left[on] = False
            if len(on) < c.min_px:
                continue
            t = np.array([-d[1], d[0], 0])
            on = on[np.argsort(p[on] @ t)]
            for piece in np.split(on, np.nonzero(np.diff(p[on] @ t) > c.gap_m)[0] + 1):
                if len(piece) >= c.min_px:
                    w = Surface(self.next, "wall", d, np.median(p[piece], 0), c.cell_m)
                    w.anchor[2] = 0.0
                    self.walls[self.next] = w
                    who[piece] = self.next
                    self.next += 1

    def _joined(self) -> list[tuple[int, int]]:
        """Join pieces of one wall: nearly parallel, on one plane where they meet, not far apart. -> [(kept, gone)]."""
        c, out = self.cfg, []
        ids = np.array(sorted(self.walls))
        if len(ids) < 2:
            return out
        n = np.array([self.walls[i].n for i in ids])
        now = np.array([self.walls[i].last == self.fi for i in ids])
        near = np.triu(n @ n.T > np.cos(np.radians(c.merge_deg)), 1) & (now[:, None] | now[None])
        for a, b in ids[np.argwhere(near)].tolist():
            if a in self.walls and b in self.walls:
                A, B = self.walls[a], self.walls[b]
                ends = B.point(np.stack([B.bounds()[:, 0], np.zeros(2)], 1))
                off, u, ba = (ends - A.anchor) @ A.n, np.sort((ends - A.anchor) @ A.u), A.bounds()[:, 0]
                # B's distance from A's plane at the point of B nearest to A's middle
                k = np.clip((ba.mean() - u[0]) / max(u[1] - u[0], 1e-6), 0, 1)
                o = np.interp(k, [0, 1], off if (ends[1] - ends[0]) @ A.u >= 0 else off[::-1])
                if abs(o) < c.dist_m and u[0] - ba[1] < c.gap_m and ba[0] - u[1] < c.gap_m:
                    A.absorb(B, c)
                    del self.walls[b]
                    self.alias[b] = a
                    out.append((a, b))
        return out

    def _tall(self, w: Surface) -> bool:
        top, f, c = w.bounds()[1, 1], self.floor_z, self.cfg.min_top_m
        return f is not None and (top > f + c or (self.ceil_z is not None and self.ceil_z > f + c and top > self.ceil_z - 0.3))

    def _confirm(self, w: Surface) -> None:
        """High enough; or, where the camera never looks that high, wide, seen a few times and never seen over."""
        b, c = w.bounds(), self.cfg
        w.solid = w.area >= c.min_area_m2 and (self._tall(w) or (
            w.over < 2 and w.seen >= 3 and w.area >= 2 * c.min_area_m2 and b[1, 0] - b[0, 0] >= 1.0))

    # --------------------------------------------------------------------------------------------------- output
    def place(self, i: int) -> tuple[list, list] | None:
        """World centre and size (axis-aligned) of a surface."""
        s = self.surfaces.get(self.resolve(i))
        if s is None:
            return None
        (u0, v0), (u1, v1) = s.bounds()
        q = s.point(np.array([[u0, v0], [u0, v1], [u1, v0], [u1, v1]])) @ self.R
        lo, hi = q.min(0), q.max(0)
        return [round(float(x), 3) for x in (lo + hi) / 2], [round(float(x), 3) for x in hi - lo]

    def mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """World vertices [n, 3], triangles [m, 3], surface id of each triangle."""
        V, F, S = [], [], []
        for i, s in self.surfaces.items():
            for u0, v0, u1, v1 in s.rectangles():
                k = 4 * len(V)
                V.append(s.point(np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])))
                f = [[k, k + 1, k + 2], [k, k + 2, k + 3]]
                F += f if np.cross(s.u, s.v) @ s.n > 0 else [t[::-1] for t in f]
                S += [i, i]
        return np.concatenate(V) @ self.R if V else np.zeros((0, 3)), np.array(F, int).reshape(-1, 3), np.array(S, int)

    def to_dict(self) -> dict:
        out = []
        for i, s in sorted(self.surfaces.items()):
            c, e = self.place(i)
            (u0, v0), (u1, v1) = s.bounds()
            out.append({"id": i, "kind": s.kind, "normal": np.round(s.n @ self.R, 5).tolist(), "offset": round(s.d, 4),
                        "center": c, "size": e, "width": round(float(u1 - u0), 3), "height": round(float(v1 - v0), 3),
                        "area": round(s.area, 2), "openings": s.openings(self.floor_z) if s.kind == "wall" else [],
                        "frames": s.seen})
        return {"floor_z": self.floor_z, "ceiling_z": self.ceil_z, "up": np.round(self.R[2], 6).tolist(), "surfaces": out}

    def plan(self, width: int = 900):
        """Floor plan: floor seen (light), walls (dark), doors (green), other openings such as windows (blue)."""
        from PIL import Image, ImageDraw
        s = list(self.surfaces.values())
        if not s:
            return Image.new("RGB", (width, width), (255, 255, 255))
        P = np.concatenate([x.cells()[:, :2] for x in s if x.area > 0])
        lo, hi = P.min(0) - 0.3, P.max(0) + 0.3
        k = width / (hi - lo)[0]
        im = Image.new("RGB", (width, int((hi - lo)[1] * k)), (255, 255, 255))
        d = ImageDraw.Draw(im)
        px = lambda p: (float((p[0] - lo[0]) * k), float((hi[1] - p[1]) * k))
        if FLOOR in self.level:
            f, r = self.level[FLOOR], self.level[FLOOR].rectangles()
            for a, b in zip(f.point(r[:, :2]), f.point(r[:, 2:])):
                (x0, y1), (x1, y0) = px(a), px(b)
                d.rectangle([x0, y0, x1, y1], fill=(232, 226, 214))
        for w in s:
            if w.kind != "wall":
                continue
            seen = np.nonzero((w.score > 0).any(1))[0]
            for run in np.split(seen, np.nonzero(np.diff(seen) > 1)[0] + 1):
                e = w.point(np.array([[run[0] + w.lo[0], 0], [run[-1] + w.lo[0] + 1, 0]]) * w.cell)
                d.line([px(e[0]), px(e[1])], fill=(50, 50, 60), width=5)
            for o in w.openings(self.floor_z):
                e = w.point(np.array(o["uv"]))
                d.line([px(e[0]), px(e[1])], fill=(40, 170, 80) if o["kind"] == "door" else (70, 130, 230), width=5)
        return im

    def save(self, out: Path) -> dict:
        """structure.json, structure.npz (the images), structure.ply (mesh), structure.png (plan) -> numbers for the summary."""
        out = Path(out)
        d = self.to_dict()
        json.dump(d, open(out / "structure.json", "w"), indent=1)
        a = {"R": self.R}
        for i, s in self.surfaces.items():
            a.update({f"score_{i}": s.score, f"frame_{i}": np.stack([s.anchor, s.u, s.v, s.n, [*s.lo, s.cell]])})
        np.savez_compressed(out / "structure.npz", **a)
        V, F, S = self.mesh()
        color = {"floor": (170, 140, 110), "ceiling": (225, 225, 225)}
        with open(out / "structure.ply", "w") as f:
            f.write(f"ply\nformat ascii 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n"
                    f"element face {len(F)}\nproperty list uchar int vertex_indices\nproperty uchar red\n"
                    "property uchar green\nproperty uchar blue\nend_header\n")
            f.writelines("%.4f %.4f %.4f\n" % tuple(v) for v in V)
            kinds = {i: s.kind for i, s in self.surfaces.items()}
            f.writelines("3 %d %d %d %d %d %d\n" % (*t, *color.get(kinds[i], (150, 165, 190))) for t, i in zip(F, S))
        self.plan().save(out / "structure.png")
        walls = [s for s in d["surfaces"] if s["kind"] == "wall"]
        return {"walls": len(walls), "doors": sum(o["kind"] == "door" for w in walls for o in w["openings"]),
                "structure_triangles": len(F), "structure_kb": round(sum(s.score.size for s in self.surfaces.values()) / 1e3, 1),
                "structure_ms_median": round(float(np.median(self.ms)), 1) if self.ms else None}
