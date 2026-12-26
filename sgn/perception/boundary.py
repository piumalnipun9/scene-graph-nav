"""Is a mask a piece of wall, floor or ceiling? A linear classifier on its mean DINOv3 feature (already computed for the tracker).

boundary.npz holds the weights [384], the bias and the limit: masks scoring above it are not objects. Trained by
scripts/train_boundary.py on YOLOE masks labelled with ground truth; the limit loses 1 % of the objects of rooms left out.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("boundary.npz")


class BoundaryCheck:
    def __init__(self, path=WEIGHTS):
        z = np.load(path if Path(path).exists() else WEIGHTS.with_name(Path(path).name))
        self.w, self.b, self.limit = z["w"], float(z["b"]), float(z["limit"])

    def score(self, feat: np.ndarray) -> np.ndarray:
        """feat [n, d]: mean feature of each mask -> logit, higher = more like wall / floor / ceiling."""
        f = np.asarray(feat, np.float32)
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-8) @ self.w + self.b

    def __call__(self, feat) -> np.ndarray:
        return self.score(feat) > self.limit
