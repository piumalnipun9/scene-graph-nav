"""Dynamic Infinigen episodes (ground truth: instance maps, per-state scene graphs, change events), and the same
frames with saved detector masks."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml

from .base import root


class InfinigenSequence:
    def __init__(self, path: str):
        self.path = Path(path)
        cam = yaml.safe_load(open(self.path / "camera.yaml"))
        self.K = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]], np.float64)
        self.W, self.H = int(cam["width"]), int(cam["height"])
        self.frames_meta = json.load(open(self.path / "camera_path.json"))["frames"]
        self.n_frames = len(self.frames_meta)
        self.timeline = json.load(open(self.path / "scene_graphs" / "timeline.json"))["states"]
        self.events = json.load(open(self.path / "events.json"))["events"]

    @property
    def name(self) -> str:
        return self.path.name

    def pass_of(self, i: int) -> int:
        return int(self.frames_meta[i]["pass"])

    def rgb(self, i: int) -> np.ndarray:
        return cv2.cvtColor(cv2.imread(str(self.path / "rgb" / f"{i:06d}.png")), cv2.COLOR_BGR2RGB)

    def depth(self, i: int) -> np.ndarray:
        return np.load(self.path / "depth" / f"{i:06d}.npy").astype(np.float32)

    def instance(self, i: int) -> np.ndarray:
        return cv2.imread(str(self.path / "instance" / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)

    def pose(self, i: int) -> np.ndarray:
        return np.loadtxt(self.path / "poses" / f"{i:06d}.txt").reshape(4, 4)

    def state_index(self, i: int) -> int:
        for s in self.timeline:
            if s["start_frame"] <= i < s["end_frame"]:
                return s["state"]
        return self.timeline[-1]["state"]

    @lru_cache(maxsize=32)
    def graph(self, state: int) -> dict:
        f = next(s["file"] for s in self.timeline if s["state"] == state)
        return json.load(open(self.path / "scene_graphs" / f))

    def nodes(self, i: int) -> dict:
        """{object id (int): node} for the scene graph valid at frame i (objects only, not rooms or bulbs)."""
        return {n["id"]: n for n in self.graph(self.state_index(i))["nodes"] if isinstance(n["id"], int)}

    def changed_objects(self) -> dict:
        """{object id: event type} for objects moved, carried or removed during the episode."""
        out = {}
        for e in self.events:
            if e["type"] in ("move", "carry", "remove"):
                for o in e["objects"]:
                    out[int(o)] = e["type"]
        return out

    def object_masks(self, i: int, kinds=("countable",), min_px: int = 300):
        """(ids [N], masks [N, H, W] bool) of the frame's objects of the given scene-graph kinds."""
        inst = self.instance(i)
        nodes = self.nodes(i)
        ids, masks = [], []
        for o in np.unique(inst):
            o = int(o)
            if o == 0 or o not in nodes or nodes[o]["kind"] not in kinds:
                continue
            m = inst == o
            if m.sum() >= min_px:
                ids.append(o)
                masks.append(m)
        return np.array(ids, np.int64), (np.stack(masks) if masks else np.zeros((0, self.H, self.W), bool))


class DetectorMaskSequence:
    """A dynamic_scenes episode (its RGB, ground-truth depth, camera poses, events) with masks from our own detector
    (a mask file written by a segmenter, e.g. YOLOE + SAM2) instead of the ground-truth instance masks.

    Each detection gets an object id for evaluation only: the ground-truth instance covering >= GT_SHARE of its mask
    (countable objects), else a unique id >= UNMATCHED (a detection of no annotated object). The tracker never sees it.
    Class = the detector's label. Overlapping per-box masks are made disjoint as in VideoSequence."""
    GT_SHARE = 0.5
    UNMATCHED = 1_000_000

    def __init__(self, episode: str, masks: str = "yoloe_sam2"):
        self.gt = InfinigenSequence(str(root("dynamic") / episode))
        self.K, self.W, self.H, self.n_frames = self.gt.K, self.gt.W, self.gt.H, self.gt.n_frames
        self.events = self.gt.events
        self.name = f"det:{episode}@{masks}"
        self.path = root("det") / episode
        self.mask_file = f"masks_{masks}"
        self._masks = None

    def pass_of(self, i):
        return self.gt.pass_of(i)

    def rgb(self, i):
        return self.gt.rgb(i)

    def depth(self, i):
        return self.gt.depth(i)

    def pose(self, i):
        return self.gt.pose(i)

    def _load(self):
        if self._masks is None:
            z = np.load(self.path / f"{self.mask_file}.npz", allow_pickle=True)
            self._masks = dict(frame=z["frame"], bits=z["bits"], label=z["label"], score=z["score"])
            self._rows = {}
            for r, f in enumerate(self._masks["frame"]):
                self._rows.setdefault(int(f), []).append(r)
        return self._masks

    def _ids(self, i):
        """row -> (eval object id, mask) for frame i, masks made disjoint (smallest mask wins a shared pixel)."""
        if getattr(self, "_memo", (None,))[0] == i:
            return self._memo[1]
        m = self._load()
        rows = self._rows.get(i, [])
        full = [np.unpackbits(m["bits"][r])[: self.H * self.W].reshape(self.H, self.W).astype(bool) for r in rows]
        if len(full) > 1:
            lab = np.full((self.H, self.W), -1, np.int32)
            for k in np.argsort([-f.sum() for f in full]):
                lab[full[k]] = k
            full = [(lab == k) if (lab == k).sum() >= 0.3 * f.sum() else np.zeros_like(f) for k, f in enumerate(full)]
        inst, gn = self.gt.instance(i), self.gt.nodes(i)
        out, used = [], set()
        for k in np.argsort([-f.sum() for f in full]) if full else []:   # larger mask first claims the object
            r, mk = rows[k], full[k]
            o = self.UNMATCHED + r
            if mk.any():
                v, c = np.unique(inst[mk], return_counts=True)
                j = int(np.argmax(c))
                g = int(v[j])
                if g != 0 and g not in used and g in gn and gn[g]["kind"] == "countable" and c[j] >= self.GT_SHARE * mk.sum():
                    o = g; used.add(g)
            out.append((r, o, mk))
        self._memo = (i, out)
        return out

    def nodes(self, i):
        m = self._load()
        return {o: {"class": str(m["label"][r]), "kind": "countable"} for r, o, _ in self._ids(i)}

    def object_masks(self, i, kinds=("countable",), min_px: int = 300):
        ids, masks = [], []
        for r, o, mk in self._ids(i):              # a second detection on one object keeps its own (unmatched) id
            if mk.sum() >= min_px:
                ids.append(o); masks.append(mk)
        return np.array(ids, np.int64), (np.stack(masks) if masks else np.zeros((0, self.H, self.W), bool))
