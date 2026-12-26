"""Settings of the structure stage (configs/structure.yaml)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StructureConfig:
    cell_m: float = 0.05            # cell of the 2D image on each surface
    max_range_m: float = 8.0        # depth beyond this is not used
    dist_m: float = 0.05            # a point belongs to a wall within this distance of its plane ...
    dist_rel: float = 0.01          # ... or this share of its depth, whichever is larger
    angle_deg: float = 15.0         # ... and with its normal within this angle
    gap_m: float = 1.5              # pieces on one plane further apart than this are different walls
    merge_deg: float = 6.0          # two walls closer than this in angle, and dist_m in offset where they meet, are one
    min_px: int = 100               # points (1/4 resolution) a new wall needs in one frame
    min_area_m2: float = 0.5        # a wall counts once it covers this much ...
    min_top_m: float = 1.8          # ... and reaches this high above the floor (or the ceiling), or is never seen over
    through_m: float = 0.15         # a cell is an opening when the camera sees this far behind it
    hit: int = 2                    # score added to a cell with a wall point in it ...
    miss: int = 1                   # ... and taken from one the camera sees through
    score_min: int = -6
    score_max: int = 10


def load_config(path: str | None = None) -> StructureConfig:
    cfg = StructureConfig()
    if path:
        import yaml
        for k, v in (yaml.safe_load(open(path)) or {}).items():
            if not hasattr(cfg, k):
                raise KeyError(f"{path}: unknown structure setting {k!r}")
            setattr(cfg, k, v)
    return cfg
