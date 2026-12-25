"""Send the robot to an object of a finished run's map.

  python -m sgn.live.go_to outputs/run --to "red mug" --robot 127.0.0.1:5601
  python -m sgn.live.go_to outputs/run --to 12 --replica room_2          # Isaac Sim with a Replica scan loaded

The map and the robot must share a frame. --replica gives the transform for a scan the simulator has levelled; --frame
reads any other one (JSON: {"robot_from_map": 4x4}). --dry_run only plans. Writes go_to.json and go_to.png to the run.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path as File

import numpy as np
from scipy.ndimage import distance_transform_edt

from ..mapping.room_map import RoomMap
from ..navigation.config import load_config
from ..navigation.follow import DONE, STUCK, Follower, FollowConfig, wrap
from ..navigation.plan import draw, find_track
from ..navigation.planner import NoPath, Planner
from .client import Robot

FALLEN_M = 0.22                     # the Go2 stands with its base at about 0.3 m or more


def replica_frame(scene: str) -> np.ndarray:
    """[4, 4] scan -> Isaac Sim: the sim levels the scan and puts its floor 2 mm above z = 0."""
    from ..data.base import root
    d = json.load(open(root("replica") / "isaac" / scene / "scene.json"))
    w, x, y, z = d["level"]["orient_wxyz"]
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[2, 3] = 0.002 - d["floor_z"]
    return T


def apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.asarray(p, float) @ T[:3, :3].T + T[:3, 3]


def walk(robot: Robot, waypoints: np.ndarray, yaw: float, cfg: FollowConfig, limit_s: float, hz: float = 20.0):
    """Drive along waypoints (robot frame). -> (outcome, track [n, 6]: t, x, y, yaw, base height, tilt in degrees)."""
    f, track, start, outcome = Follower(waypoints, yaw, cfg), [], time.monotonic(), "time limit"
    pose = robot.pose()
    try:
        while time.monotonic() - start < limit_s:
            tilt = float(np.degrees(np.arccos(np.clip(pose.R[2, 2], -1, 1))))
            track.append((pose.t, *pose.p[:2], pose.yaw, pose.p[2], tilt))
            if pose.p[2] < FALLEN_M or tilt > 60:
                outcome = "fell over"
                break
            v, side, w = f.step(*pose.p[:2], pose.yaw, pose.t)
            if f.finished:
                outcome = {DONE: "arrived", STUCK: "stuck"}[f.state]
                break
            pose = robot.drive(v, w, side)
            time.sleep(1 / hz)
    finally:
        robot.stop()
    return outcome, np.array(track)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--to", required=True)
    ap.add_argument("--robot", default="127.0.0.1:5601")
    ap.add_argument("--replica")
    ap.add_argument("--frame")
    ap.add_argument("--config", default="configs/navigation.yaml")
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--limit", type=float, default=600, help="give up after this many seconds")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--out", help="folder for go_to.json / go_to.png (default: the run)")
    a = ap.parse_args()
    run = File(a.run)
    out = File(a.out or run)
    out.mkdir(parents=True, exist_ok=True)
    room = RoomMap.load(run / "room_grid.npz")
    names = {}
    if (run / "names.json").exists():
        names = {int(t): v["name"] for t, v in json.load(open(run / "names.json"))["names"].items()}
    tid = find_track(a.to, names)
    T = replica_frame(a.replica) if a.replica else np.array(json.load(open(a.frame))["robot_from_map"], float) if a.frame \
        else np.eye(4)
    back = np.linalg.inv(T)
    with Robot(a.robot) as robot:
        pose = robot.pose()
        planner = Planner(room, load_config(a.config))
        try:
            path = planner.to_object(apply(back, pose.p), tid)
        except NoPath as e:
            raise SystemExit(f"no path: {e}")
        way = apply(T, path.waypoints)
        face = T[:3, :3] @ room.grid.R.T @ [np.cos(path.yaw), np.sin(path.yaw), 0]      # levelled -> map -> robot
        yaw = float(np.arctan2(face[1], face[0]))
        print(f"track {tid} ({names.get(tid)}): {path.length_m:.2f} m, {len(way)} waypoints, "
              f"to stop {path.target_m:.2f} m from it", flush=True)
        if a.dry_run:
            print(np.round(way, 2).tolist(), f"heading {yaw:.2f}")
            return
        outcome, track = walk(robot, way, yaw, FollowConfig(speed=a.speed), a.limit)
        end = robot.pose()
    seg = np.vstack([p + (q - p) * np.linspace(0, 1, 200)[:, None] for p, q in zip(way[:-1, :2], way[1:, :2])])
    off = np.linalg.norm(track[:, None, 1:3] - seg[None], axis=-1).min(1)
    # how close the robot's centre came to a mapped obstacle, and how close the planned path does
    clear = distance_transform_edt(room.grid.state != 1) * room.grid.resolution
    size = np.array(clear.shape) - 1
    closest = [float(clear[tuple(np.clip(room.grid.to_cell(apply(back, np.c_[q, np.zeros(len(q))])), 0, size).T)].min())
               for q in (track[:, 1:3], seg)]
    r = {"track": tid, "name": names.get(tid), "outcome": outcome, "planned_m": round(path.length_m, 2),
         "walked_m": round(float(np.linalg.norm(np.diff(track[:, 1:3], axis=0), axis=1).sum()), 2),
         "seconds": round(float(track[-1, 0] - track[0, 0]), 1), "off_path_m_max": round(float(off.max()), 3),
         "closest_m": round(closest[0], 2), "planned_closest_m": round(closest[1], 2),
         "end_error_m": round(float(np.linalg.norm(end.p[:2] - way[-1, :2])), 3),
         "heading_error_rad": round(abs(wrap(end.yaw - yaw)), 3), "base_height_m_min": round(float(track[:, 4].min()), 3),
         "tilt_deg_max": round(float(track[:, 5].max()), 1),
         "waypoints": np.round(way, 3).tolist(), "walked": np.round(track[::5], 3).tolist()}
    json.dump(r, open(out / "go_to.json", "w"))
    im = draw(room, path, tid)
    from PIL import ImageDraw
    g = room.grid
    q = (g.levelled(apply(back, np.c_[track[:, 1:3], np.zeros(len(track))]))[:, :2] - g.origin) / g.resolution * 4
    ImageDraw.Draw(im).line([(float(x), float(im.height - y)) for x, y in q], fill=(0, 150, 60), width=2)
    im.save(out / "go_to.png")
    print({k: v for k, v in r.items() if k not in ("waypoints", "walked")}, flush=True)
    raise SystemExit(0 if outcome == "arrived" else 2)


if __name__ == "__main__":
    main()
