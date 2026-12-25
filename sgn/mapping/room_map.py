"""A finished or current room map as plain arrays: what the planner takes, and what room_grid.npz holds."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label

from .grid2d import Grid2D


@dataclass
class RoomMap:
    grid: Grid2D                    # the 2D map; its cell [ix, iy] is the column [ix, iy, :] of the 3D one
    score: np.ndarray               # [nx, ny, nz] int8: > 0 occupied, < 0 free, 0 unknown
    owner: np.ndarray               # [nx, ny, nz] int16: track id, -1 = none
    lo: np.ndarray                  # [3] integer coordinates of cell [0, 0, 0]; its corner is lo * resolution (levelled)
    camera: np.ndarray              # [3] world: where the camera was last

    @classmethod
    def of(cls, g) -> "RoomMap":
        """g: RoomGrid. Raises ValueError while there is no floor in the map."""
        return cls(g.flatten(), g.score.cpu().numpy(), g.owner.cpu().numpy(), g.lo.copy(), g.camera)

    def object_cells(self, tid: int) -> np.ndarray:
        """[n, 3] occupied cells of a track above the floor (the floor cells it stands on can carry its id), without the
        specks its masks left on other things: connected pieces under a fifth of the largest one."""
        piece, n = label((self.owner == tid) & (self.score > 0), np.ones((3, 3, 3)))
        size = np.bincount(piece.ravel(), minlength=n + 1)
        size[0] = 0
        c = np.argwhere((size >= 0.2 * max(size.max(), 1))[piece])
        z = (c[:, 2] + self.lo[2] + 0.5) * self.grid.resolution - self.grid.floor_z
        return c[z > 1.5 * self.grid.resolution] if (z > 1.5 * self.grid.resolution).any() else c

    def save(self, path) -> None:
        g = self.grid
        np.savez_compressed(path, score=self.score, owner=self.owner, lo=self.lo, camera=self.camera, voxel_m=g.resolution,
                            R=g.R, state2d=g.state, owner2d=g.owner, origin2d=g.origin, floor_z=g.floor_z)

    @classmethod
    def load(cls, path) -> "RoomMap":
        z = np.load(path)
        return cls(Grid2D(z["state2d"], z["owner2d"], z["origin2d"], float(z["voxel_m"]), float(z["floor_z"]), z["R"]),
                   z["score"], z["owner"], z["lo"], z["camera"])
