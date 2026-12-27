"""Settings of the mapping stage (configs/mapping.yaml)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MappingConfig:
    voxel_m: float = 0.05           # cell of the 2D map, and the smallest leftover voxel
    max_range_m: float = 5.0        # depth beyond this is not used
    max_extent_m: float = 60.0      # points further than half of this from the camera are ignored
    min_height_m: float = 0.10      # 2D map: obstacles between these heights above the floor
    max_height_m: float = 1.40
    floor_z: float | None = None    # floor height in the levelled frame; None = the structure stage's
    object_voxel_m: float = 0.10    # an object's voxels are drawn at most this wide; what they then miss are leftovers
    leftover_cells: int = 512       # voxels for unidentified things, per 1 m tile of floor


def load_config(path: str | None = None) -> MappingConfig:
    cfg = MappingConfig()
    if path:
        import yaml
        for k, v in (yaml.safe_load(open(path)) or {}).items():
            if not hasattr(cfg, k):
                raise KeyError(f"{path}: unknown mapping setting {k!r}")
            setattr(cfg, k, v)
    return cfg
