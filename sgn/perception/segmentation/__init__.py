"""Mask sources. Every segmenter: masks(i, rgb) -> (masks [N, H, W] bool, ids [N] or None, labels [N]).
ids are evaluation ids (ground truth) when the sequence has them, else None.

  gt          the sequence's own masks: ground-truth instances, or detector masks saved with it (det:, video:@...)
  yoloe       prompt-free YOLOE-seg
  yoloe_sam2  prompt-free YOLOE boxes, masks refined by box-prompted SAM2
  panoptic    Mask2Former panoptic (ADE20K); stuff classes (wall, floor, ...) dropped
"""
from __future__ import annotations

from ...core.registry import SEGMENTERS
from . import gt, panoptic, yoloe  # noqa: F401  (register)


def make_segmenter(cfg, sequence, min_px: int, device: str = "cuda"):
    """cfg: perception.config.SegmentationConfig."""
    if cfg.backend == "gt":
        return SEGMENTERS.build("gt", sequence, min_px)
    return SEGMENTERS.build(cfg.backend, min_px=min_px, device=device, **cfg.params)
