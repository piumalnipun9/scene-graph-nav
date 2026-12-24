"""Plan a path in a finished run's map.

  python -m sgn.navigation.plan outputs/run --to 12              # a track id
  python -m sgn.navigation.plan outputs/run --to "red mug"       # words of a name in names.json
  python -m sgn.navigation.plan outputs/run --to 12 --start 1.0 -0.5 0

Starts where the camera was last, unless --start (world x y z) is given. Writes path.json and path.png to the run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path as File

import numpy as np

from ..mapping.room_map import RoomMap
from .config import load_config
from .planner import NoPath, Planner


def find_track(text: str, names: dict[int, str]) -> int:
    """A track id, or the one track whose name has all the words."""
    if text.isdigit():
        return int(text)
    words = text.lower().split()
    hit = {t: n for t, n in names.items() if set(words) <= set((n or "").lower().split())}
    exact = {t: n for t, n in hit.items() if n.lower() == text.lower()}
    hit = exact or hit
    if len(hit) == 1:
        return next(iter(hit))
    raise SystemExit(f"{text!r}: " + (f"several tracks match, pick an id: {hit}" if hit else f"no such name. Known: {names}"))


def draw(room, path, tid=None, scale: int = 4):
    from PIL import Image, ImageDraw
    im = room.grid.image()
    if tid is not None:
        c = room.object_cells(tid)
        im[im.shape[0] - 1 - c[:, 1], c[:, 0]] = (240, 150, 0)
    im = Image.fromarray(im)
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    q = (room.grid.levelled(path.waypoints)[:, :2] - room.grid.origin) / room.grid.resolution * scale
    pts = [(float(x), float(im.height - y)) for x, y in q]
    dr = ImageDraw.Draw(im)
    dr.line(pts, fill=(210, 30, 30), width=3)
    for (x, y), col in ((pts[0], (0, 150, 60)), (pts[-1], (210, 30, 30))):
        dr.ellipse([x - 6, y - 6, x + 6, y + 6], fill=col)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--to", required=True)
    ap.add_argument("--start", type=float, nargs=3)
    ap.add_argument("--config", default="configs/navigation.yaml")
    a = ap.parse_args()
    run = File(a.run)
    room = RoomMap.load(run / "room_grid.npz")
    names = {}
    if (run / "names.json").exists():
        names = {int(t): v["name"] for t, v in json.load(open(run / "names.json"))["names"].items()}
    tid = find_track(a.to, names)
    try:
        p = Planner(room, load_config(a.config)).to_object(a.start or room.camera, tid)
    except NoPath as e:
        raise SystemExit(f"no path: {e}")
    json.dump({"track": tid, "name": names.get(tid), "waypoints": np.round(p.waypoints, 3).tolist(), "yaw": round(p.yaw, 3),
               "length_m": round(p.length_m, 2), "target_m": round(p.target_m, 2), "visible": p.visible,
               "unseen_start_m": round(p.unseen_start_m, 2)}, open(run / "path.json", "w"), indent=1)
    draw(room, p, tid).save(run / "path.png")
    print(f"track {tid} ({names.get(tid)}): {p.length_m:.2f} m, {len(p.waypoints)} waypoints, stops {p.target_m:.2f} m from it"
          + ("" if p.visible else " (view blocked)"))


if __name__ == "__main__":
    main()
