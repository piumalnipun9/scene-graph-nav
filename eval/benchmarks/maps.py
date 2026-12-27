"""The grid-free map (sgn/mapping/scene_map.py) beside the 5 cm voxel grid: same tracks, same paths to plan.

  python -m eval.benchmarks.maps living_room_s0_ep005 replica:room_2 replica:room_2=<cache made with a detector>.npz

One tracking pass per sequence builds both maps. Truth for obstacles 0.10 to 1.40 m above the floor: the scan's mesh
(Replica), or the exact depth of all frames after the last change (Infinigen, and only what those frames saw).
  free_m2         free floor
  wrong_free      share of the free cells with a true obstacle in them; _alone: and no mapped obstacle in the 8 cells around
  no_truth        share of the obstacle cells where no frame at all measured an obstacle within 10 cm
  reached, clear  objects with a path to them; smallest distance of each path to a true obstacle (m): worst, 5 %, median
  ghosts          cells that moved and removed objects left empty: how many, and how many are still occupied
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from eval.baselines.voxel_grid import GridConfig, GridStage, RoomMap
from sgn.core.camera import backproject
from sgn.data.base import open_sequence, root, set_roots
from sgn.data.cache import CachedSequence, find
from sgn.mapping import FREE, OCCUPIED, SceneMapper, load_config
from sgn.navigation import NoPath, Planner, load_config as load_navigation
from sgn.structure import Structure, load_config as load_structure
from sgn.tracking import load_config as load_tracking, track_sequence


def keep_rows(path: str, cache) -> None:
    """Drop a detector's wall, floor and ceiling masks, as the pipeline does."""
    from sgn.perception.boundary import BoundaryCheck
    drop = BoundaryCheck()(np.load(path)["mask_mean"].astype(np.float32))
    cache.rows = [r[~drop[r]] for r in cache.rows]


def run(name: str, path: str | None, raw: bool):
    seq, cache = open_sequence(name), CachedSequence(path or find("data/cache", name))
    if path and not raw:
        keep_rows(path, cache)
    up = getattr(seq, "up", (0, 0, 1))
    old, st = GridStage(GridConfig(), up), Structure(load_structure("configs/structure.yaml"), up)
    new, now, depth = SceneMapper(load_config("configs/mapping.yaml"), st), {}, {}

    def frames():
        for frame, dets, rows in cache:
            now.update(frame=frame, dets=dets)
            yield frame, dets, rows

    def after(ids, trk):
        f = now["frame"]
        h, w = f.shape
        m = np.stack([np.unpackbits(d.mask_q)[:h * w].reshape(h, w) for d in now["dets"]]).astype(bool) if ids else None
        d = seq.depth(int(cache.frames[f.index]))
        old.step(d, f.K, f.c2w, m, ids, trk.mem)
        full = None
        if m is not None:
            y, x = np.minimum(np.arange(d.shape[0]) // f.q, h - 1), np.minimum(np.arange(d.shape[1]) // f.q, w - 1)
            full = m.any(0)[y][:, x]
        st.frame(d, f.K, f.c2w, full)
        new.step(f.K, f.c2w, m, ids, trk.mem)
        depth[f.index] = (d[::2, ::2].astype(np.float16), f.c2w)
    track_sequence(frames(), load_tracking("configs/tracking.yaml", device="cuda"), len(cache.gt_id), after_step=after)
    return seq, cache, old, new, depth


def truth(seq, name, cache, depth, floor, R, cfg, every=False):
    """Levelled points of true obstacles at the robot's height, thinned to one per 1.5 cm."""
    if name.startswith("replica:"):
        P = np.asarray(seq.tree.data) @ R.T
    else:
        last = max([int(e["frame"]) for e in seq.events or []], default=-1)
        K = seq.K / [[2], [2], [1]]
        parts, last = [], -1 if every else last
        for i, (d, c2w) in depth.items():
            if cache.frames[i] > last:
                d = d.astype(np.float32)
                p = backproject(np.where(d < cfg.max_range_m, d, 0), K, c2w, np.ones(d.shape, bool)) @ R.T
                parts.append(p[np.unique(np.floor(p / 0.015).astype(np.int64), axis=0, return_index=True)[1]])
        P = np.concatenate(parts) if parts else np.zeros((0, 3))
    h = P[:, 2] - floor
    P = P[(h > 0.10) & (h < 1.40)]
    return P[np.unique(np.floor(P / 0.015).astype(np.int64), axis=0, return_index=True)[1]]


def cells(xy, g):
    c = np.floor((xy - g.origin) / g.resolution).astype(int)
    m = np.zeros(g.state.shape, bool)
    m[tuple(c[((c >= 0) & (c < m.shape)).all(1)].T)] = True
    return m


def dense(way, step=0.02):
    return np.vstack([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / step)))[:, None]
                      for a, b in zip(way[:-1], way[1:])] or [way])


def score(room, T, tree, ever, start, tids, nav) -> tuple[dict, dict]:
    g = room.grid
    true, free, occ = cells(T[:, :2], g), g.state == FREE, g.state == OCCUPIED
    centre = g.levelled(g.to_world(np.argwhere(occ)))[:, :2]
    alone = true & ~binary_dilation(occ, np.ones((3, 3)))
    r = {"free_m2": round(float(free.sum()) * g.resolution ** 2, 1), "wrong_free": round(float(true[free].mean()), 4),
         "wrong_free_alone": round(float(alone[free].mean()), 5), "no_truth": round(float((ever.query(centre)[0] > 0.10).mean()), 4)}
    t = time.perf_counter()
    pl, paths, fail = Planner(room, nav), {}, {}
    for i in tids:
        try:
            paths[i] = pl.to_object(start, i)
        except NoPath as e:
            fail[i] = str(e)
    r.update(reached=len(paths), view_clear=sum(p.visible for p in paths.values()), failed=fail,
             plan_ms=round(1000 * (time.perf_counter() - t) / max(len(tids), 1)))
    if paths:
        near = {i: float(tree.query(g.levelled(dense(p.waypoints[1 if p.unseen_start_m else 0:]))[:, :2])[0].min())
                for i, p in paths.items()}
        v = np.array(list(near.values()))
        r.update(clear=[round(float(x), 3) for x in (v.min(), np.percentile(v, 5), np.median(v))],
                 worst=min(near, key=near.get), under_25cm=int((v < 0.25).sum()),
                 length=round(float(np.median([p.length_m for p in paths.values()])), 2),
                 target=round(float(np.median([p.target_m for p in paths.values()])), 2))
    return r, paths


def ghosts(seq, cache, depth, old, room) -> dict:
    """Old places of moved objects (cells of the 5 cm grid) where nothing was measured afterwards: occupied in each map?"""
    g, last = old.grid, {}
    for e in seq.events or []:
        if e["type"] in ("move", "carry", "remove"):
            for o in e["objects"]:
                last.setdefault(int(o), []).append(int(e["frame"]))
    if not last:
        return {}
    vol, hit = ({o: np.zeros(tuple(g.shape), bool) for o in last} for _ in range(2))

    def put(m, P):
        i = np.floor(P @ g.R.T / g.s).astype(int) - g.lo
        m[tuple(i[((i >= 0) & (i < g.shape)).all(1)].T)] = True
    K = seq.K / [[2], [2], [1]]
    for k, (d, c2w) in depth.items():
        i, d = int(cache.frames[k]), d.astype(np.float32)
        d, inst, every = np.where(d < g.cfg.max_range_m, d, 0), seq.instance(int(cache.frames[k]))[::2, ::2], None
        for o, ev in last.items():
            if i < ev[0] and (inst == o).sum() > 12:
                put(vol[o], backproject(d, K, c2w, inst == o))
            elif i >= ev[-1]:
                every = backproject(d, K, c2w, np.ones(d.shape, bool)) if every is None else every
                put(hit[o], every)
    left = np.logical_or.reduce([vol[o] & ~hit[o] for o in last])
    c = (np.argwhere(left) + g.lo + 0.5) * g.s
    d = np.abs(c[:, None] - room.points[None]).max(-1) if len(c) else np.zeros((0, 1))
    inside = (d <= np.maximum(room.size, g.s) / 2).any(1)
    return {"left": len(c), "old": int((g.score.cpu().numpy()[left] > 0).sum()), "new": int(inside.sum()),
            "new_by": {k: int((d <= np.maximum(room.size, g.s) / 2)[:, m].any(1).sum()) for k, m in
                       (("objects", room.owner >= 0), ("walls", room.owner == -2), ("leftovers", room.owner == -1))}}


def picture(rooms, paths, T):
    from PIL import Image, ImageDraw
    k, lo = 5, np.min([r.grid.origin for r in rooms], 0)
    hi = np.max([r.grid.origin + np.array(r.grid.state.shape) * r.grid.resolution for r in rooms], 0)
    res, out = rooms[0].grid.resolution, []
    n = np.rint((hi - lo) / res).astype(int)
    for r, ps in zip(rooms, paths):
        g, a = r.grid, np.full((*n, 3), 160, np.uint8)
        o = np.rint((g.origin - lo) / res).astype(int)
        a[o[0]:o[0] + g.state.shape[0], o[1]:o[1] + g.state.shape[1]] = g.image()[::-1].transpose(1, 0, 2)
        im = Image.fromarray(a.transpose(1, 0, 2)[::-1]).resize((int(n[0]) * k, int(n[1]) * k), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        px = lambda xy: [(float(x), float(im.height - y)) for x, y in (xy - lo) / res * k]
        for x, y in px(T[::7, :2]):
            dr.point((x, y), fill=(255, 150, 0))
        for p in ps.values():
            dr.line(px(g.levelled(p.waypoints)[:, :2]), fill=(210, 30, 30), width=2)
        out.append(im)
    im = Image.new("RGB", (sum(i.width for i in out) + 10, out[0].height), (255, 0, 255))
    im.paste(out[0], (0, 0))
    im.paste(out[1], (out[0].width + 10, 0))
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sequences", nargs="+", help="name, or name=<cache.npz> for a detector's masks")
    ap.add_argument("--out", default="outputs/maps")
    ap.add_argument("--raw", action="store_true", help="keep a detector's masks of walls and floors")
    a = ap.parse_args()
    import yaml
    set_roots(**(yaml.safe_load(open("configs/pipeline.yaml")).get("paths") or {}))
    nav = load_navigation("configs/navigation.yaml")
    for arg in a.sequences:
        name, _, path = arg.partition("=")
        seq, cache, old, new, depth = run(name, path or None, a.raw)
        out = Path(a.out) / (name.replace(":", "__") + ("_detector" if path else ""))
        out.mkdir(parents=True, exist_ok=True)
        rooms = RoomMap.of(old.grid), new.map()
        g = rooms[1].grid
        T = truth(seq, name, cache, depth, g.floor_z, g.R, new.cfg)
        tree, start = cKDTree(T[:, :2]), rooms[0].camera
        ever = cKDTree(truth(seq, name, cache, depth, g.floor_z, g.R, new.cfg, True)[:, :2])
        if name.startswith("replica:"):
            start = np.array([*json.load(open(root("replica") / "isaac" / name.split(":")[1] / "scene.json"))["spawn"], g.floor_z]) @ g.R
        tids = [n.tid for n in old_nodes(new) if n.hits >= 2]
        res = [score(r, T, tree, ever, start, tids, nav) for r in rooms]
        b = new.bytes()
        r = {"sequence": out.name, "frames": len(new.ms), "objects": len(tids), "floor_z": [round(x.grid.floor_z, 3) for x in rooms],
             "grid": res[0][0], "scene": res[1][0], "ghosts": ghosts(seq, cache, depth, old, rooms[1]),
             "kb": {"grid": old.grid.bytes // 1000, **{k: v // 1000 for k, v in b.items()}},
             "ms": {"grid": round(float(np.median(old.ms)), 1), "scene": round(float(np.median(new.ms)), 1),
                    "structure": round(float(np.median(new.st.ms)), 1)},
             "voxels": {"grid_occupied": int((old.grid.score > 0).sum()), "leftover": int(sum(len(v.cnt) for v in new.left.values()))}}
        rooms[1].save(out / "room_map.npz")
        picture(rooms, [x[1] for x in res], T).save(out / "compare.png")
        json.dump(r, open(out / "result.json", "w"), indent=1)
        print(json.dumps(r), flush=True)


def old_nodes(new):
    return [n for n in new.nodes if n.state != 2]


if __name__ == "__main__":
    main()
