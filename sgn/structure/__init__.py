"""The room's boundary: floor, ceiling and walls as flat surfaces with outlines and openings, shared by relations and map."""
from .config import StructureConfig, load_config
from .ids import CEILING, FLOOR, WALL0, structure_name
from .structure import DS, Structure

__all__ = ["Structure", "StructureConfig", "load_config", "structure_name", "FLOOR", "CEILING", "WALL0", "DS"]
