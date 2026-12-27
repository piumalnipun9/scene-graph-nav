"""What relations need to know of the room at one frame, small enough to send to another process."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass
class Surfaces:
    frame: int
    floor_z: float | None
    alias: dict                                         # joined pieces of a wall: old id -> id
    places: dict                                        # id -> (world centre, size)
    regions: dict = field(default_factory=dict)         # this frame: {id: mask at 1/DS resolution}
    cells: dict = field(default_factory=dict)           # world points of the surfaces in `regions`

    @classmethod
    def of(cls, structure, frame: int) -> "Surfaces":
        return cls(frame, structure.floor_z, dict(structure.alias), {i: structure.place(i) for i in structure.surfaces},
                   dict(structure.regions), {i: structure.points(i).astype(np.float32) for i in structure.regions})

    def light(self) -> "Surfaces":
        return replace(self, regions={}, cells={})

    def resolve(self, i: int) -> int:
        while i in self.alias:
            i = self.alias[i]
        return i

    def points(self, i: int) -> np.ndarray:
        return self.cells[self.resolve(i)]

    def place(self, i: int):
        return self.places.get(self.resolve(i))
