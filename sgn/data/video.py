"""A prepared phone video: RGB, metric depth, poses and intrinsics from a reconstruction, masks from a segmenter."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


class VideoSequence:
    def __init__(self, path: str, masks: str = "masks"):
        """masks: which mask file to use (masks = Mask2Former, masks_yoloe_sam2 = YOLOE-pf + SAM2)."""
        self.path = Path(path)
        self.mask_file = masks
        self.meta = json.load(open(self.path / "frames.json"))
        self.srcs = [f["src"] for f in self.meta["frames"]]
        self.K = np.load(self.path / "K.npy").astype(np.float64)
        self._poses = np.load(self.path / "poses.npy")
        self.H, self.W = cv2.imread(str(self.path / "rgb" / f"{self.srcs[0]:06d}.jpg")).shape[:2]
        self.n_frames = len(self.srcs)
        self.name = f"video:{self.path.name}" + ("" if masks == "masks" else "@" + masks.replace("masks_", ""))
        self.events = []
        self._masks = None

    def pass_of(self, i):
        return 0

    def rgb(self, i):
        return cv2.cvtColor(cv2.imread(str(self.path / "rgb" / f"{self.srcs[i]:06d}.jpg")), cv2.COLOR_BGR2RGB)

    def depth(self, i):
        return np.load(self.path / "depth" / f"{self.srcs[i]:06d}.npy").astype(np.float32)

    def pose(self, i):
        return self._poses[self.srcs[i]].astype(np.float64)

    def _load_masks(self):
        if self._masks is None:
            z = np.load(self.path / f"{self.mask_file}.npz", allow_pickle=True)
            self._masks = dict(frame=z["frame"], bits=z["bits"], label=z["label"], score=z["score"])
            self._rows = [np.nonzero(self._masks["frame"] == i)[0] for i in range(self.n_frames)]
        return self._masks

    def nodes(self, i):
        m = self._load_masks()
        return {int(r): {"class": str(m["label"][r]), "kind": "countable"} for r in self._rows[i]}

    def object_masks(self, i, kinds=("countable",), min_px: int = 300):
        """Masks of frame i. Per-box masks (YOLOE + SAM2) can overlap (a part inside its whole); they are made disjoint
        like a panoptic map: every pixel goes to the smallest mask that covers it, and a mask left with < 30 % of its
        area (a near-duplicate of a smaller one) is dropped. Mask2Former's panoptic masks are already disjoint."""
        m = self._load_masks()
        rows = list(self._rows[i])
        full = [np.unpackbits(m["bits"][r])[: self.H * self.W].reshape(self.H, self.W).astype(bool) for r in rows]
        if self.mask_file != "masks" and len(full) > 1:
            order = np.argsort([-f.sum() for f in full])                  # largest first, smaller ones paint over
            lab = np.full((self.H, self.W), -1, np.int32)
            for k in order:
                lab[full[k]] = k
            full = [(lab == k) if (lab == k).sum() >= 0.3 * f.sum() else np.zeros_like(f) for k, f in enumerate(full)]
        ids, masks = [], []
        for r, mk in zip(rows, full):
            if mk.sum() >= min_px:
                ids.append(int(r)); masks.append(mk)
        return np.array(ids, np.int64), (np.stack(masks) if masks else np.zeros((0, self.H, self.W), bool))
