"""Perception: (RGB, depth, pose, intrinsics) of one image -> masks -> the tracker's Frame and Detections.

Perception(cfg, sequence) runs the configured segmenter, then FeatureExtractor.

Steps per frame: DINOv3 feature map (and its pooled copy), 3D lifting of every mask (masks with fewer than 10 valid
depth points are dropped), detector masks that look like wall / floor / ceiling dropped (boundary.py), DINOv3 tokens and SigLIP embeddings of the kept masks, masks / depth at 1/q resolution.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.structures import Detection, Frame
from .boundary import BoundaryCheck
from .config import FeatureConfig, PerceptionConfig
from .features.dino import DinoTokens
from .features.lifting import lift_objects_gpu, object_geometry, quarter_depth, quarter_masks
from .features.siglip import SigLIP
from .features.tokens import object_token
from .segmentation import make_segmenter


@dataclass
class FrameRecord:
    frame: Frame
    detections: list[Detection]
    keep: np.ndarray                    # indices of the input masks that became detections
    parts: dict                         # DINOv3 token parts of the kept masks (for the cache)
    masks: np.ndarray | None = None     # [n, H, W] full-resolution masks of the detections (relations stage)
    fmap_full: object = None            # the frame's full DINOv3 map, [42, 42, d] torch (relations stage)
    depth: np.ndarray | None = None     # full-resolution depth in metres (relations stage)
    rgb: np.ndarray | None = None       # the frame's image [H, W, 3] uint8 (naming stage)


class FeatureExtractor:
    def __init__(self, cfg: FeatureConfig, device: str = "cuda", seed: int = 0):
        self.cfg, self.device = cfg, device
        self.dino = DinoTokens(cfg.dino, cfg.dino_size, device)
        self.siglip = SigLIP(cfg.siglip, device, cfg.crop_context)
        self.rng = np.random.default_rng(seed)
        self.boundary = None                    # BoundaryCheck, for a detector's masks

    def __call__(self, index: int, rgb: np.ndarray, depth: np.ndarray, c2w: np.ndarray, K: np.ndarray,
                 masks: np.ndarray, gt_ids: np.ndarray | None = None) -> FrameRecord:
        q = self.cfg.quarter
        fmap = self.dino.feature_map(rgb)
        frame = Frame(index=index, c2w=c2w, K=K, depth_q=quarter_depth(depth, q), q=q,
                      fmap=DinoTokens.pooled(fmap, self.cfg.fmap_grid))
        if len(masks) == 0:
            return FrameRecord(frame, [], np.zeros(0, int), {}, depth=depth, rgb=rgb)
        if self.device == "cuda":
            geo = lift_objects_gpu(depth, K, c2w, masks, self.rng, self.cfg.dense_points)
        else:
            geo = [object_geometry(depth, K, c2w, m, self.rng, self.cfg.dense_points) for m in masks]
        keep = np.array([i for i, g in enumerate(geo) if g is not None], int)
        if not len(keep):
            return FrameRecord(frame, [], keep, {}, depth=depth, rgb=rgb)
        masks = masks[keep]
        parts = self.dino.object_tokens(fmap, masks)
        if self.boundary is not None:
            ok = ~self.boundary(parts["mask_mean"])
            if not ok.any():
                return FrameRecord(frame, [], np.zeros(0, int), {}, depth=depth, rgb=rgb)
            keep, masks, parts = keep[ok], masks[ok], {k: v[ok] for k, v in parts.items()}
        tokens = object_token({"grid": parts["grid"], "mask_mean": parts["mask_mean"]})
        sig = self.siglip.embed(rgb, parts["boxes"])
        mq = quarter_masks(masks, q)
        dets = [Detection(token=tokens[k], sig=sig[k], centroid=geo[i]["centroid"], extent=geo[i]["extent"],
                          dense=geo[i]["dense"], mask_q=np.packbits(mq[k]), box_q=(parts["boxes"][k] / q).astype(np.float32),
                          gt_id=int(gt_ids[i]) if gt_ids is not None else -1)
                for k, i in enumerate(keep)]
        return FrameRecord(frame, dets, keep, parts, masks=masks, fmap_full=fmap, depth=depth, rgb=rgb)


class Perception:
    """Segmenter + feature extraction for one sequence: perception(fi, i) -> (FrameRecord, class labels of the kept
    detections). fi: index among the processed frames; i: the sequence's frame number."""

    def __init__(self, cfg: PerceptionConfig, sequence, device: str = "cuda"):
        self.seq = sequence
        self.seg = make_segmenter(cfg.segmentation, sequence, cfg.features.min_mask_px, device)
        self.fx = FeatureExtractor(cfg.features, device)
        if cfg.features.boundary and cfg.segmentation.backend != "gt":
            self.fx.boundary = BoundaryCheck(cfg.features.boundary)

    def __call__(self, fi: int, i: int):
        rgb = self.seq.rgb(i)
        masks, ids, labels = self.seg.masks(i, rgb)
        rec = self.fx(fi, rgb, self.seq.depth(i), self.seq.pose(i), self.seq.K, masks, ids)
        return rec, [labels[k] for k in rec.keep]
