"""Room map: a coarse occupied / free / unknown voxel grid of everything the camera saw, flattened to 2D for planning."""
from .config import MappingConfig, load_config
from .grid2d import FREE, OCCUPIED, UNKNOWN, Grid2D
from .room_grid import RoomGrid
from .stage import MappingStage

__all__ = ["MappingConfig", "load_config", "RoomGrid", "Grid2D", "MappingStage", "FREE", "OCCUPIED", "UNKNOWN"]
