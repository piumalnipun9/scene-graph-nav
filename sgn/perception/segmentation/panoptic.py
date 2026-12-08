"""Mask2Former panoptic segmentation (Swin-L, ADE20K): the thing segments are the masks; stuff classes (wall, floor,
ceiling, ...) are fused and dropped. Panoptic masks never overlap."""
from __future__ import annotations

import numpy as np

from ...core.registry import SEGMENTERS

ADE_STUFF = {"wall", "floor", "ceiling", "building", "sky", "tree", "road", "grass", "sidewalk", "earth", "mountain",
             "water", "sea", "field", "sand", "river", "hill", "land", "skyscraper", "path", "runway", "dirt track",
             "lake", "waterfall", "house", "hovel", "tower", "bridge", "pier"}


@SEGMENTERS.register("panoptic")
class PanopticSegmenter:
    def __init__(self, model: str = "facebook/mask2former-swin-large-ade-panoptic", threshold: float = 0.5,
                 min_px: int = 300, device: str = "cuda"):
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        self.torch, self.device = torch, device
        self.proc = AutoImageProcessor.from_pretrained(model)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(model).to(device).eval()
        self.names = {int(k): v.strip() for k, v in self.model.config.id2label.items()}
        self.stuff_ids = {k for k, v in self.names.items() if v in ADE_STUFF}
        self.threshold, self.min_px = threshold, min_px

    def masks(self, i, rgb):
        H, W = rgb.shape[:2]
        inp = self.proc(images=rgb, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**inp)
        pan = self.proc.post_process_panoptic_segmentation(out, threshold=self.threshold, target_sizes=[(H, W)],
                                                           label_ids_to_fuse=self.stuff_ids)[0]
        seg = pan["segmentation"].cpu().numpy()
        ms, labels = [], []
        for s in pan["segments_info"]:
            if s["label_id"] in self.stuff_ids:
                continue
            m = seg == s["id"]
            if m.sum() >= self.min_px:
                ms.append(m); labels.append(self.names[s["label_id"]])
        return (np.stack(ms) if ms else np.zeros((0, H, W), bool)), None, labels
