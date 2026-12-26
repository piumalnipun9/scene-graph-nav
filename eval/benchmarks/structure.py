"""Check the room boundary (sgn/structure) against ground truth. Object masks and depth are the sequence's own.

  python -m eval.benchmarks.structure living_room_s0_ep005 replica:office_4 [--stride 6] [--out dir] [--old]

On points of ground-truth walls the camera saw (a sample of every frame, not used by the method in any other way):
  found        share within 7.5 cm of a wall surface cell; dist_cm: median distance to its plane
  wall_cells   share of the wall surface cells with a ground-truth wall (or door / window) point within 10 cm
  false_open   share of the opening cells with such a wall point within 5 cm (a wall called an opening)
  path         where the camera's own path crosses a wall's outline: through an opening, a cell never seen, or
               solid wall (an error: the camera cannot go through a wall)
--old: the axis-aligned wall finder used before, kept in this file, on found / wall_cells (its voxel points).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from sgn.data.base import open_sequence, set_roots
from sgn.structure import DS, Structure, WALL0, load_config
from sgn.structure.points import VoxelPoints, normals, world_grid

WALLS = {"wall", "wall /other room"}
IN_WALL = WALLS | {"door", "window", "doorframe", "door frame", "window frame", "blinds", "curtain", "wall-plug", "switch",
                   "vent", "panel", "windows"}


class OldWalls:
    """The finder before sgn/structure: walls along the x and y axes only, split by offset."""

    def __init__(self):
        self.planes, self.points = [], VoxelPoints()

    def frame(self, depth, K, c2w, covered, floor_z, ceil_z):
        P, valid = world_grid(depth, K, c2w, DS)
        n, ok = normals(P, valid, c2w[:3, 3])
        ok &= ~covered[DS // 2::DS, DS // 2::DS][:ok.shape[0], :ok.shape[1]]
        z, ang = P[..., 2], np.degrees(np.arctan2(n[..., 1], n[..., 0]))
        ok &= (np.abs(n[..., 2]) < 0.15) & (z > (floor_z or -np.inf) + 0.05) & (z < (ceil_z or np.inf) - 0.05)
        ok &= np.abs(ang - np.round(ang / 90) * 90) < 12
        p, ax = P[ok], np.round(ang[ok] / 90).astype(int) % 4
        off = np.where(ax % 2 == 0, p[:, 0], p[:, 1])
        for a in range(4):
            b = np.round(off / 0.1).astype(int)
            for k in np.unique(b[ax == a]):
                s = (ax == a) & (b == k)
                if s.sum() >= 100:
                    o = float(np.median(off[s]))
                    i = next((i for i, (x, y) in enumerate(self.planes) if x == a and abs(y - o) < 0.1), None)
                    if i is None:
                        i = len(self.planes)
                        self.planes.append((a, o))
                    self.points.add(WALL0 + i, p[s])


def path(walls, cam) -> dict:
    out = {"opening": 0, "not_seen": 0, "solid": 0}
    for s in walls:
        h = (cam - s.anchor) @ s.n
        for i in np.nonzero(np.sign(h[1:]) != np.sign(h[:-1]))[0]:
            k = h[i] / (h[i] - h[i + 1])
            c = np.floor(s.uv(cam[i] + k * (cam[i + 1] - cam[i])) / s.cell).astype(int) - s.lo
            if (c >= 0).all() and (c < s.score.shape).all():
                v = s.score[tuple(c)]
                out["solid" if v > 0 else "opening" if v < 0 else "not_seen"] += 1
    return out


def check(name: str, stride: int, out: str | None, old: bool) -> dict:
    seq = open_sequence(name)
    st, prev, rng = Structure(load_config("configs/structure.yaml"), getattr(seq, "up", (0, 0, 1))), OldWalls(), np.random.default_rng(0)
    gt, inwall, cam = [], [], []
    for i in range(0, seq.n_frames, stride):
        depth, c2w, nodes = seq.depth(i), seq.pose(i), seq.nodes(i)
        kinds = {n["kind"] for n in nodes.values()} - {"room"}
        ids, ms = seq.object_masks(i, kinds=kinds, min_px=1)
        inst = np.zeros((seq.H, seq.W), np.int64)
        obj = np.zeros((seq.H, seq.W), bool)
        cls = [str(nodes[int(o)]["class"]) for o in ids]
        for k, (o, m) in enumerate(zip(ids, ms)):
            inst[m] = 1 if cls[k] in WALLS else 2 if cls[k] in IN_WALL else 0
            if nodes[int(o)]["kind"] == "countable":
                obj |= m
        st.frame(depth, seq.K, c2w, obj)
        if old:
            prev.frame(depth, seq.K, c2w, obj, st.floor_z, st.ceil_z)
        P, valid = world_grid(np.where(depth < st.cfg.max_range_m, depth, 0), seq.K, c2w, DS)
        lab = inst[DS // 2::DS, DS // 2::DS][:P.shape[0], :P.shape[1]]
        for lst, m in ((gt, valid & (lab == 1)), (inwall, valid & (lab > 0))):
            p = P[m]
            lst.append(p[rng.choice(len(p), min(len(p), 1500), replace=False)])
        cam.append(c2w[:3, 3])
    lev = lambda x: np.concatenate(x) @ st.R.T
    gt, inwall, cam = lev(gt), lev(inwall), np.array(cam) @ st.R.T
    if st.floor_z is not None:
        gt = gt[gt[:, 2] > st.floor_z + 0.1]
    walls = [s for s in st.surfaces.values() if s.kind == "wall"]
    solid, own = np.concatenate([s.cells() for s in walls]), np.concatenate([np.full((s.score > 0).sum(), k) for k, s in enumerate(walls)])
    empty = np.concatenate([s.cells(-1) for s in walls])
    d, j = cKDTree(solid).query(gt, distance_upper_bound=0.075)
    ok = np.isfinite(d)
    n, a = np.stack([s.n for s in walls])[own[j[ok]]], np.stack([s.anchor for s in walls])[own[j[ok]]]
    tree = cKDTree(inwall)
    r = {"sequence": name, "walls": len(walls), "at_an_angle": int(sum(abs(s.n[:2]).max() < np.cos(np.radians(12)) for s in walls)),
         "found": round(float(ok.mean()), 4) if len(gt) else None, "dist_cm": round(100 * float(np.median(np.abs(((gt[ok] - a) * n).sum(1)))), 2) if ok.any() else None,
         "wall_cells": round(float((tree.query(solid)[0] < 0.10).mean()), 4),
         "false_open": round(float((cKDTree(gt).query(empty)[0] < 0.05).mean()), 4) if len(empty) else None,
         "open_m2": round(len(empty) * st.cfg.cell_m ** 2, 1),
         "path": path(walls, cam), "ms": round(float(np.median(st.ms)), 1),
         "not_wall": sorted((round(1 - float((tree.query(s.cells())[0] < 0.10).mean()), 2), s.id, round(s.area, 1))
                            for s in walls if (tree.query(s.cells())[0] < 0.10).mean() < 0.5)}
    if old:
        q = np.concatenate([p for p in prev.points.pts.values()]) @ st.R.T
        r["old"] = {"walls": len(prev.planes), "found": round(float((cKDTree(q).query(gt)[0] < 0.075).mean()), 4) if len(gt) else None,
                    "wall_cells": round(float((tree.query(q)[0] < 0.10).mean()), 4)}
    if out:
        o = Path(out) / name.replace(":", "__").replace("+", "--")
        o.mkdir(parents=True, exist_ok=True)
        r.update(st.save(o))
        np.save(o / "camera.npy", cam)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sequences", nargs="+")
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--out")
    ap.add_argument("--old", action="store_true")
    a = ap.parse_args()
    import yaml
    set_roots(**(yaml.safe_load(open("configs/pipeline.yaml")).get("paths") or {}))
    for s in a.sequences:
        print(json.dumps(check(s, a.stride, a.out, a.old)), flush=True)


if __name__ == "__main__":
    main()
