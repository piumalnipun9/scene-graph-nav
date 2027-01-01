"""Prompt-free YOLOE-seg masks, optionally refined by box-prompted SAM2.

  yoloe        YOLOE's own masks (no text prompt; the -pf checkpoint's class guess is kept as a display label only)
  yoloe_sam2   each YOLOE box prompts SAM2 (hiera-large); YOLOE's mask is kept where SAM2 returns nothing
Masks of wall / floor / ceiling, masks under min_px and masks filling more than max_share of the image are dropped.
Per-box masks can overlap. First, of masks that cover nearly the same pixels (IoU >= same_iou) only the surest stays: one thing
outlined twice. Which of the others lay inside which is kept (`inside`), for the tracker (tracking/parts.py); only for SAM2's masks:
YOLOE's own are too rough for it, and different objects became one. Then they are made
disjoint like a panoptic map: each pixel goes to the smallest mask covering it, and a mask left with < 30 % of its area is dropped.
"""
from __future__ import annotations

import sys

import numpy as np
import torch

from ...core.registry import SEGMENTERS

DROP_WORDS = ("wall", "floor", "ceiling")


def disjoint(masks: torch.Tensor, keep_share: float = 0.3) -> torch.Tensor:
    """masks [n, H, W] bool -> the same with every pixel in the smallest mask covering it only."""
    if len(masks) < 2:
        return masks
    area = masks.sum((1, 2))
    rank = torch.empty_like(area)
    rank[torch.argsort(-area, stable=True)] = torch.arange(1, len(masks) + 1, device=area.device)   # 1 = largest
    top = torch.zeros(masks.shape[1:], dtype=rank.dtype, device=masks.device)
    for m, r in zip(masks, rank):
        top = torch.maximum(top, m * r)
    out = masks & (top[None] == rank[:, None, None])
    return out & (out.sum((1, 2)) >= keep_share * area)[:, None, None]


def overlaps(masks: torch.Tensor, step: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """[n, H, W] -> (shared pixels [n, n], area [n]), counted on every step-th pixel."""
    m = masks[:, step // 2::step, step // 2::step].flatten(1).float()
    c = (m @ m.T).cpu().numpy()
    return c, np.diag(c).copy()


def one_each(common: np.ndarray, area: np.ndarray, sure: np.ndarray, same_iou: float) -> list[int]:
    """The masks that stay when, of those covering nearly the same pixels, only the surest is kept."""
    iou = common / np.maximum(area[:, None] + area[None] - common, 1)
    keep = []
    for k in np.argsort(-sure, kind="stable"):
        if all(iou[k, j] < same_iou for j in keep):
            keep.append(int(k))
    return sorted(keep)


@SEGMENTERS.register("yoloe")
class YOLOESegmenter:
    def __init__(self, weights: str, conf_thresh: float = 0.30, iou_thresh: float = 0.5, img_size: int = 640,
                 max_share: float = 1.0, min_px: int = 300, device: str = "cuda", sam2: dict | None = None,
                 same_iou: float = 1.1, inside: float = 1.1):
        from ultralytics import YOLOE
        self.model = YOLOE(weights)
        self.conf, self.iou, self.imgsz, self.min_px, self.device = conf_thresh, iou_thresh, img_size, min_px, device
        self.max_share, self.same_iou, self.part = max_share, same_iou, inside     # above 1: off
        self.inside: list[tuple[int, int]] = []     # last image: (i, j), most of mask i lay inside mask j before the cut
        self.sam = None
        if sam2:
            if sam2.get("src"):
                sys.path.insert(0, sam2["src"])
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            self.sam = SAM2ImagePredictor(build_sam2(sam2.get("config", "sam2_hiera_l.yaml"), sam2["checkpoint"],
                                                     device=device))

    @torch.no_grad()
    def masks(self, i, rgb):
        """-> (masks [n, H, W] bool, on the GPU if the model is, None, labels)."""
        H, W = rgb.shape[:2]
        self.inside = []
        r = self.model.predict(source=np.ascontiguousarray(rgb[..., ::-1]), conf=self.conf, iou=self.iou,
                               imgsz=self.imgsz, device=self.device, verbose=False, retina_masks=True)[0]
        if r.masks is None or r.boxes is None or not len(r.boxes):
            return np.zeros((0, H, W), bool), None, []
        ms = r.masks.data > 0.5
        if ms.shape[1:] != (H, W):
            ms = torch.nn.functional.interpolate(ms[None].float(), (H, W), mode="nearest")[0] > 0
        boxes = r.boxes.xyxy.cpu().numpy()
        labels = [str(r.names[int(c)]) for c in r.boxes.cls.cpu().numpy()]
        sure = r.boxes.conf.cpu().numpy()
        if self.sam is not None:
            half = torch.autocast("cuda", torch.float16, enabled=str(self.device).startswith("cuda"))    # twice as fast, same masks
            with torch.inference_mode(), half:
                self.sam.set_image(rgb)
                ref, good, _ = self.sam.predict(box=boxes.astype(np.float32), multimask_output=False)
            ref = torch.as_tensor(np.asarray(ref).reshape(len(boxes), H, W) > 0, device=ms.device)
            sure = sure * np.clip(np.asarray(good).reshape(-1), 0, 1)
            ms = torch.where((ref.sum((1, 2)) < 20)[:, None, None], ms, ref)
        return self.clean(ms, labels, sure)

    def clean(self, ms: torch.Tensor, labels: list[str], sure: np.ndarray):
        """The detector's masks as they come -> what masks() returns."""
        H, W = ms.shape[1:]
        none = np.zeros((0, H, W), bool), None, []
        area = ms.sum((1, 2)).tolist()
        keep = [k for k in range(len(ms)) if not any(w in labels[k].lower() for w in DROP_WORDS)
                and area[k] <= self.max_share * H * W]
        if not keep:
            return none
        common, size = overlaps(ms[keep])
        if self.same_iou <= 1:
            one = one_each(common, size, sure[keep], self.same_iou)
            keep, common, size = [keep[k] for k in one], common[np.ix_(one, one)], size[one]
        ms = disjoint(ms[keep])
        left = [k for k, n in enumerate(ms.sum((1, 2)).tolist()) if n >= self.min_px]
        if not left:
            return none
        at = {k: n for n, k in enumerate(left)}
        self.inside = [(at[a], at[b]) for a in left for b in left
                       if size[a] < size[b] and common[a, b] >= self.part * size[a] and size[a] > 0]
        return ms[left], None, [labels[keep[k]] for k in left]


@SEGMENTERS.register("yoloe_sam2")
def yoloe_sam2(**kw):
    if not kw.get("sam2"):
        raise ValueError("yoloe_sam2 needs perception.yaml -> segmentation.yoloe_sam2.sam2 (checkpoint, src)")
    return YOLOESegmenter(**kw)
