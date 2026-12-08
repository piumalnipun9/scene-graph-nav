"""The tracker's DINOv3 object token from its stored parts."""
from __future__ import annotations

import numpy as np

TOKEN_PARTS = ("grid", "mask_mean", "text")     # concatenated in this order; each part and the whole unit-normalised


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def object_token(parts: dict) -> np.ndarray:
    """DINOv3 object token(s) from their parts: unit(concat(unit(grid), unit(mask_mean)[, unit(text)]))."""
    n = len(next(iter(parts.values())))
    tok = np.concatenate([_unit(np.asarray(parts[p]).reshape(n, -1).astype(np.float32))
                          for p in TOKEN_PARTS if p in parts], 1)
    return _unit(tok).astype(np.float32)
