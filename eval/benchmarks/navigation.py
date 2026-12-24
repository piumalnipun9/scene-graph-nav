"""Paths to every tracked object, on maps written by eval.benchmarks.mapping (outputs/mapping/<sequence>).

  python -m eval.benchmarks.navigation replica:room_2 living_room_s0_ep005 [--maps outputs/mapping]

Start: the Isaac Sim spawn point (Replica, data/replica/isaac/<scene>/scene.json) or the last camera position.
clearance: the smallest distance from any path to a real obstacle (Replica: the scan's mesh, not our map), without the
first leg when the robot starts in unseen floor. Also writes <maps>/<sequence>/paths.png with all paths.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path as File

import numpy as np
from scipy.spatial import cKDTree

from sgn.data.base import open_sequence, root
from sgn.mapping import RoomMap
from sgn.navigation import NoPath, Planner, load_config


def dense(way: np.ndarray, step: float = 0.02) -> np.ndarray:
    return np.vstack([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / step)))[:, None]
                      for a, b in zip(way[:-1], way[1:])] or [way])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sequences", nargs="+")
    ap.add_argument("--maps", default="outputs/mapping")
    ap.add_argument("--config", default="configs/navigation.yaml")
    a = ap.parse_args()
    from PIL import Image, ImageDraw
    for name in a.sequences:
        d = File(a.maps) / name.replace(":", "__")
        room, cfg = RoomMap.load(d / "room_grid.npz"), load_config(a.config)
        g = room.grid
        names = {int(t): v["name"] for t, v in json.load(open(d / "names.json"))["names"].items()}
        start, tree = room.camera, None
        if name.startswith("replica:"):
            info = json.load(open(root("replica") / "isaac" / name.split(":")[1] / "scene.json"))
            start = np.array([*info["spawn"], g.floor_z]) @ g.R
            V = g.levelled(np.asarray(open_sequence(name).tree.data))
            h = V[:, 2] - g.floor_z
            tree = cKDTree(V[(h > 0.10) & (h < 1.40)][:, :2])
        t = time.perf_counter()
        pl = Planner(room, cfg)
        setup, ms, paths, failed = 1000 * (time.perf_counter() - t), [], {}, {}
        for tid in sorted(names):
            t = time.perf_counter()
            try:
                paths[tid] = pl.to_object(start, tid)
                ms.append(1000 * (time.perf_counter() - t))
            except NoPath as e:
                failed[f"{tid} {names[tid]}"] = str(e)
        r = {"sequence": name, "objects": len(names), "reached": len(paths), "view_clear": sum(p.visible for p in paths.values()),
             "failed": failed, "setup_ms": round(setup, 1)}
        if paths:
            P = paths.values()
            r.update(plan_ms_median=round(float(np.median(ms)), 1), plan_ms_max=round(max(ms), 1),
                     length_m_median=round(float(np.median([p.length_m for p in P])), 2),
                     target_m_median=round(float(np.median([p.target_m for p in P])), 2),
                     target_m_max=round(max(p.target_m for p in P), 2), unseen_start_m=round(max(p.unseen_start_m for p in P), 2))
            if tree is not None:
                near = {t: float(tree.query(g.levelled(dense(p.waypoints[1 if p.unseen_start_m else 0:]))[:, :2])[0].min())
                        for t, p in paths.items()}
                r.update(clearance_m_min=round(min(near.values()), 3), clearance_m_median=round(float(np.median(list(near.values()))), 3),
                         start_clearance_m=round(float(tree.query(g.levelled(start)[:2])[0]), 3))
        im = Image.fromarray(g.image())
        im = im.resize((im.width * 5, im.height * 5), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        for p in paths.values():
            q = (g.levelled(p.waypoints)[:, :2] - g.origin) / g.resolution * 5
            xy = [(float(x), float(im.height - y)) for x, y in q]
            dr.line(xy, fill=(210, 30, 30), width=2)
            dr.ellipse([xy[-1][0] - 4, xy[-1][1] - 4, xy[-1][0] + 4, xy[-1][1] + 4], fill=(210, 30, 30))
        im.save(d / "paths.png")
        json.dump(r, open(d / "navigation.json", "w"), indent=1)
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
