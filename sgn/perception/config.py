"""Perception settings (configs/perception.yaml holds the same values; load_config() reads it)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FeatureConfig:
    """Per-detection features (perception/features/)."""
    dino: str = "models/dinov3-vits16plus-pretrain-lvd1689m"   # DINOv3 ViT-S+/16 (Hugging Face format)
    dino_size: int = 672            # input resolution (square)
    siglip: str = ""                # a SigLIP model as a second appearance cue ("google/siglip-so400m-patch14-384"); "" = off
    crop_context: float = 0.15      # SigLIP crop = box + this share of its size on each side
    quarter: int = 4                # masks and depth kept at 1/quarter resolution for the 2D cues
    dense_points: int = 256         # points per detection (farthest-point sampled from the lifted mask)
    min_mask_px: int = 300          # smaller masks are not tracked
    boundary: str = "sgn/perception/boundary.npz"   # check that drops detector masks of wall / floor / ceiling; "" = off
    fmap_grid: int = 21             # pooled feature map per frame (presence check)


@dataclass
class SegmentationConfig:
    """Which masks are used and the segmenter's settings (perception/segmentation/)."""
    backend: str = "gt"             # gt (the sequence's own masks) | yoloe | yoloe_sam2 | panoptic
    params: dict = field(default_factory=dict)


@dataclass
class PerceptionConfig:
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)


def load_config(path: str | None = None) -> PerceptionConfig:
    cfg = PerceptionConfig()
    if path:
        import yaml
        y = yaml.safe_load(open(path)) or {}
        seg = y.get("segmentation") or {}
        cfg.segmentation.backend = seg.get("backend", cfg.segmentation.backend)
        cfg.segmentation.params = dict(seg.get(cfg.segmentation.backend) or {})
        for k, v in (y.get("features") or {}).items():
            if not hasattr(cfg.features, k):
                raise KeyError(f"FeatureConfig has no setting '{k}'")
            setattr(cfg.features, k, v)
    return cfg
