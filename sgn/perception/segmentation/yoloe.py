"""Prompt-free YOLOE-seg masks, optionally refined by box-prompted SAM2.

  yoloe        YOLOE's own masks (no text prompt; the -pf checkpoint's class guess is kept as a display label only)
  yoloe_sam2   each YOLOE box prompts SAM2 (hiera-large); YOLOE's mask is kept where SAM2 returns nothing
Masks of wall / floor / ceiling, masks under min_px and masks filling more than max_share of the image are dropped.
Per-box masks can overlap (a part inside its whole); they are made disjoint like a panoptic map: each pixel goes to the
smallest mask covering it, and a mask left with < 30 % of its area (a near-duplicate of a smaller one) is dropped.
"""
from __future__ import annotations

import sys

import numpy as np

from ...core.registry import SEGMENTERS

DROP_WORDS = ("wall", "floor", "ceiling")


def disjoint(masks: list[np.ndarray], keep_share: float = 0.3) -> list[np.ndarray]:
    if len(masks) < 2:
        return masks
    H, W = masks[0].shape
    lab = np.full((H, W), -1, np.int32)
    for k in np.argsort([-m.sum() for m in masks]):       # largest first, smaller ones paint over
        lab[masks[k]] = k
    return [(lab == k) if (lab == k).sum() >= keep_share * m.sum() else np.zeros_like(m) for k, m in enumerate(masks)]


@SEGMENTERS.register("yoloe")
class YOLOESegmenter:
    def __init__(self, weights: str, conf_thresh: float = 0.30, iou_thresh: float = 0.5, img_size: int = 640,
                 max_share: float = 1.0, min_px: int = 300, device: str = "cuda", sam2: dict | None = None):
        from ultralytics import YOLOE
        self.model = YOLOE(weights)
        self.conf, self.iou, self.imgsz, self.min_px, self.device = conf_thresh, iou_thresh, img_size, min_px, device
        self.max_share = max_share
        self.sam = None
        if sam2:
            if sam2.get("src"):
                sys.path.insert(0, sam2["src"])
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            self.sam = SAM2ImagePredictor(build_sam2(sam2.get("config", "sam2_hiera_l.yaml"), sam2["checkpoint"],
                                                     device=device))

    def masks(self, i, rgb):
        import cv2
        import torch
        H, W = rgb.shape[:2]
        r = self.model.predict(source=np.ascontiguousarray(rgb[..., ::-1]), conf=self.conf, iou=self.iou,
                               imgsz=self.imgsz, device=self.device, verbose=False, retina_masks=True)[0]
        if r.masks is None or r.boxes is None or not len(r.boxes):
            return np.zeros((0, H, W), bool), None, []
        ms = r.masks.data.cpu().numpy() > 0.5
        if ms.shape[1:] != (H, W):
            ms = np.stack([cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for m in ms])
        boxes = r.boxes.xyxy.cpu().numpy()
        labels = [str(r.names[int(c)]) for c in r.boxes.cls.cpu().numpy()]
        if self.sam is not None:
            with torch.inference_mode():
                self.sam.set_image(rgb)
                ref, _, _ = self.sam.predict(box=boxes.astype(np.float32), multimask_output=False)
            ref = np.asarray(ref).reshape(len(boxes), H, W) > 0
            empty = ref.reshape(len(boxes), -1).sum(1) < 20
            ref[empty] = ms[empty]
            ms = ref
        keep = [k for k in range(len(ms)) if not any(w in labels[k].lower() for w in DROP_WORDS)
                and ms[k].sum() <= self.max_share * H * W]
        ms = disjoint([ms[k] for k in keep])
        out = [(m, labels[k]) for m, k in zip(ms, keep) if m.sum() >= self.min_px]
        if not out:
            return np.zeros((0, H, W), bool), None, []
        return np.stack([m for m, _ in out]), None, [l for _, l in out]


@SEGMENTERS.register("yoloe_sam2")
def yoloe_sam2(**kw):
    if not kw.get("sam2"):
        raise ValueError("yoloe_sam2 needs perception.yaml -> segmentation.yoloe_sam2.sam2 (checkpoint, src)")
    return YOLOESegmenter(**kw)
