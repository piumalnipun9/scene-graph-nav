"""Which view of a track to name it from, and when to name or rename it. Pure numpy, no torch."""
from __future__ import annotations

import numpy as np


def view_score(mask: np.ndarray) -> float:
    """Larger is better: pixels of the mask, halved when the mask touches the image border (the object is cut off).
    Masks that are tiny give the captioner too little to see, so the stage ignores scores under min_view."""
    n = float(np.count_nonzero(mask))
    if n == 0:
        return 0.0
    edge = mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
    return n * (0.5 if edge else 1.0)


def due(score: float, named: dict | None, frame: int, min_view: float, gain: float, gap: int) -> bool:
    """Name a track from this view? Yes when it has no name yet and the view is big enough, or when the view is
    `gain` times better than the one behind its name and `gap` frames have passed since."""
    if score < min_view:
        return False
    if named is None:
        return True
    return score >= gain * named["view_score"] and frame - named["frame"] >= gap
