"""The room map flattened to the floor plane: what a 2D planner (A*, Nav2) works on."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UNKNOWN, FREE, OCCUPIED = -1, 0, 1


@dataclass
class Grid2D:
    """Cell [ix, iy] covers origin + [ix, iy] * resolution to one resolution further, in the levelled frame."""
    state: np.ndarray               # [nx, ny] int8: UNKNOWN | FREE | OCCUPIED
    owner: np.ndarray               # [nx, ny] int32: track id of an object in an occupied cell, -1 = none
    origin: np.ndarray              # [2] levelled x, y of the corner of cell [0, 0]
    resolution: float
    floor_z: float                  # levelled frame
    R: np.ndarray                   # [3, 3] levelled = R @ world

    def levelled(self, p_world: np.ndarray) -> np.ndarray:
        return np.asarray(p_world, float) @ self.R.T

    def on_floor(self, p_world: np.ndarray) -> np.ndarray:
        """[3] world point -> the floor point below it (world)."""
        q = self.levelled(p_world)
        q[2] = self.floor_z
        return q @ self.R

    def to_cell(self, p_world: np.ndarray) -> np.ndarray:
        """World points [..., 3] -> cell indices [..., 2] (may lie outside the grid)."""
        q = self.levelled(p_world)
        return np.floor((q[..., :2] - self.origin) / self.resolution).astype(int)

    def to_world(self, cell: np.ndarray) -> np.ndarray:
        """Cell indices [..., 2] -> world points [..., 3] on the floor, at the cell centres."""
        xy = self.origin + (np.asarray(cell, float) + 0.5) * self.resolution
        return np.concatenate([xy, np.full(xy.shape[:-1] + (1,), self.floor_z)], -1) @ self.R

    def image(self) -> np.ndarray:
        """[ny, nx, 3] uint8, y up: free white, unknown grey, obstacles black, cells of tracked objects blue."""
        im = np.full(self.state.shape + (3,), 160, np.uint8)
        im[self.state == FREE] = 255
        im[self.state == OCCUPIED] = 0
        im[(self.state == OCCUPIED) & (self.owner >= 0)] = (40, 90, 200)
        return im.transpose(1, 0, 2)[::-1]
