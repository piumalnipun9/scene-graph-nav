"""Settings of the mapping stage (configs/mapping.yaml)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MappingConfig:
    voxel_m: float = 0.05
    max_range_m: float = 5.0        # depth beyond this adds no surfaces
    hit: int = 3                    # score added to a cell with a depth point in it ...
    miss: int = 2                   # ... and taken from a cell the camera sees through
    footprint: float = 0.5          # share of a cell's width in the image that must be clear before it is lowered
    score_min: int = -4             # limits of the score: how fast a cell can change its mind
    score_max: int = 10
    max_extent_m: float = 60.0      # points that would make the grid larger than this are ignored
    min_height_m: float = 0.10      # 2D map: obstacles between these heights above the floor
    max_height_m: float = 1.40
    floor_z: float | None = None    # floor height in the levelled frame; None = found from the map
    device: str = "cuda"


def load_config(path: str | None = None, device: str | None = None) -> MappingConfig:
    cfg = MappingConfig()
    if path:
        import yaml
        for k, v in (yaml.safe_load(open(path)) or {}).items():
            if not hasattr(cfg, k):
                raise KeyError(f"{path}: unknown mapping setting {k!r}")
            setattr(cfg, k, v)
    if device:
        cfg.device = device
    return cfg
