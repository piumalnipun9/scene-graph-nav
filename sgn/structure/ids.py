"""Ids and names of the room's boundary surfaces, shared by relations, scene graph and map (object ids stay below)."""
from __future__ import annotations

FLOOR, CEILING, WALL0 = 1_000_000, 1_000_001, 1_000_002


def structure_name(i: int) -> str | None:
    return None if i < FLOOR else "floor" if i == FLOOR else "ceiling" if i == CEILING else "wall"
