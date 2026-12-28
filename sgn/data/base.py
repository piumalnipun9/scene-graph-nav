"""What every sequence reader provides, where the datasets are, and open_sequence(name).

A sequence (one reader class per dataset) has
  name, n_frames, K (3x3), W, H, events (ground-truth change events: [{"frame", "type", "objects"}], may be empty)
  up (optional): the world's up direction, when it is not +z
  rgb(i) uint8 HxWx3, depth(i) float32 metres (0 = none), pose(i) 4x4 camera-to-world (OpenCV axes)
  object_masks(i, min_px) -> (ids [N], masks [N, H, W] bool): ground-truth instances, or saved detector masks with
                              evaluation ids; nodes(i) -> {id: {"class", "kind"}}  (kind: countable | structural)

Names (open_sequence):
  <ROOM>_epNNN                 dynamic Infinigen episode (roots.dynamic): objects moved / carried / removed while the
                               camera walks through; ground-truth instance masks and change events
  det:<episode>[@<masks>]      the same frames with saved detector masks (roots.det/<episode>/masks_<masks>.npz); each
                               mask gets the id of the ground-truth instance covering >= 50 % of it, for scoring only
  replica:<scene>              Replica (NICE-SLAM renders), static; instance masks from the habitat mesh
  3rscan:<scan>[+<rescan>]     3RScan (real RGB-D); with a rescan: the reference capture, then the rescan aligned to
                               it, with the metadata's moved / removed objects as change events
  video:<dir>[@<masks>]        a prepared phone video (roots.video/<dir>: rgb/, depth/, K.npy, poses.npy,
                               frames.json, masks*.npz); no ground truth
  recorded:<dir>[@<scene>]     frames of a live session (sgn.live.run --record); with a scene, a simulated Replica room,
                               the ground truth of that room
  live:<host>:<port>           a robot's camera, through ros2/sgn_bridge.py (sgn/live/session.py); never ends

Dataset locations: configs/pipeline.yaml -> paths (set_roots), or the SGN_<NAME>_ROOT environment variables.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOTS = {
    "dynamic": os.environ.get("SGN_DYNAMIC_ROOT", "data/dynamic"),
    "det": os.environ.get("SGN_DET_ROOT", "data/det"),
    "video": os.environ.get("SGN_VIDEO_ROOT", "data/video"),
    "replica": os.environ.get("SGN_REPLICA_ROOT", "data/replica"),
    "rscan": os.environ.get("SGN_RSCAN_ROOT", "data/3rscan"),
}


def set_roots(**paths) -> None:
    for k, v in paths.items():
        if k not in ROOTS:
            raise KeyError(f"unknown dataset root '{k}'; known: {sorted(ROOTS)}")
        if v:
            ROOTS[k] = os.path.expanduser(str(v))


def root(name: str) -> Path:
    return Path(ROOTS[name])


STUFF = {"wall", "floor", "ceiling", "other", "window", "door", "beam", "pillar", "undefined", "stair", "stairs",
         "rug", "mat", "blinds", "curtain", "panel", "vent", "wall-plug", "switch", "handrail", "pipe", "doorframe",
         "door frame", "window frame", "windows", "carpet", "shower curtain", "radiator", "heater", "object", "column",
         "railing", "otherstructure", "wall frame", "ceiling light", "light", "floor mat", "wall /other room", "item", "decoration", "bar",
         "rack", "cable", "socket", "power socket", "stand", "frame"}


def kind(label: str) -> str:
    return "structural" if label in STUFF else "countable"


class LabelMapSequence:
    """Base for readers whose ground truth is a per-pixel object id map (labels(i))."""
    events: list = []

    def pass_of(self, i: int) -> int:
        return 0

    def object_masks(self, i: int, kinds=("countable",), min_px: int = 300):
        lab = self.labels(i)
        nodes = self.nodes(i)
        ids, masks = [], []
        for o in np.unique(lab):
            o = int(o)
            if o <= 0 or o not in nodes or nodes[o]["kind"] not in kinds:
                continue
            m = lab == o
            if m.sum() >= min_px:
                ids.append(o); masks.append(m)
        return np.array(ids, np.int64), (np.stack(masks) if masks else np.zeros((0, self.H, self.W), bool))


def open_sequence(name: str):
    if name.startswith("replica:"):
        from .replica import ReplicaSequence
        return ReplicaSequence(name.split(":", 1)[1])
    if name.startswith("3rscan:"):
        from .rscan import RScanSequence
        return RScanSequence(*name.split(":", 1)[1].split("+"))
    if name.startswith("det:"):
        from .infinigen import DetectorMaskSequence
        e, _, m = name.split(":", 1)[1].partition("@")
        return DetectorMaskSequence(e, m or "yoloe_sam2")
    if name.startswith("video:"):
        from .video import VideoSequence
        v, _, m = name.split(":", 1)[1].partition("@")
        return VideoSequence(str(root("video") / v), f"masks_{m}" if m else "masks")
    if name.startswith("recorded:"):
        from .replica import RobotRecording
        d, _, scene = name.split(":", 1)[1].partition("@")
        return RobotRecording(d, scene)
    if name.startswith("live:"):
        from .live import LiveSequence
        return LiveSequence(name.split(":", 1)[1])
    from .infinigen import InfinigenSequence
    return InfinigenSequence(str(root("dynamic") / name))


def file_name(name: str) -> str:
    """A sequence name as a file name (cache files, saved ids)."""
    return name.replace(":", "__").replace("+", "--").replace("/", "_")
