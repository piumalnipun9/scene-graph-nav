"""What perception hands to tracking: one Frame per image and one Detection per object mask in it.

Both are produced by perception/pipeline.py from (RGB, depth, camera pose, intrinsics, masks), or read back from a
detection cache (data/cache.py). World frame: the sequence's own; poses are camera-to-world in OpenCV axes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Frame:
    index: int                      # position in the processed sequence (0, 1, 2, ...)
    c2w: np.ndarray                 # [4, 4] camera-to-world
    K: np.ndarray                   # [3, 3] full-resolution intrinsics
    depth_q: np.ndarray             # [h, w] depth at 1/q resolution: nearest valid depth of each q x q block, 0 = none
    q: int                          # quarter factor (masks and depth_q are at 1/q of the image)
    fmap: np.ndarray | None = None  # [G, G, d] pooled image features (presence check), or None

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.depth_q.shape)


@dataclass
class Detection:
    token: np.ndarray               # unit DINOv3 object token
    sig: np.ndarray | None          # unit SigLIP embedding of the box crop, or None
    centroid: np.ndarray            # [3] world, from the eroded mask
    extent: np.ndarray              # [3] 5-95 % range of the lifted points along the world axes
    dense: np.ndarray               # [256, 3] farthest-point samples of the lifted mask (prefixes are well spread)
    mask_q: np.ndarray              # packed bits of the mask at 1/q resolution
    box_q: np.ndarray               # [4] xyxy at 1/q resolution
    gt_id: int = -1                 # ground-truth object id (evaluation only, never used for decisions)
    cover_ok: np.ndarray | None = None   # [256] bool: dense points that are not isolated (filled in by the tracker)
    clean: np.ndarray | None = None      # the points that go into the object's voxels (filled in by the tracker)
    pref: np.ndarray | None = None       # pooled features under the mask (filled in by the tracker for presence)
    inside: tuple = ()              # places in the frame's list of the detections whose whole masks this one lay in (detector masks)
    room: float | None = None       # how much it looks like wall, floor or ceiling (perception/boundary.py; 0 = undecided)


def one_per_track(ids: list, masks) -> list[int]:
    """Places of the detections to use where a track may count once: if several have the same id (an object and a piece of it,
    tracking/parts.py), the one with the largest mask."""
    if len(set(ids)) == len(ids):
        return list(range(len(ids)))
    best: dict = {}
    for k, t in enumerate(ids):
        n = int(np.count_nonzero(masks[k])) if ids.count(t) > 1 else 0
        if t not in best or n > best[t][0]:
            best[t] = (n, k)
    return sorted(k for _, k in best.values())
