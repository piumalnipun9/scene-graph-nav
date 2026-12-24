"""Mapping stage: after tracking, every frame's depth goes into the room grid, with the tracker's ids as owners.

The tracker starts an object's shape afresh when it finds the object at a new place (moved), and hands a merged track
the newer track's shape. Both mean that the object's old cells are out of date: they are cleared then, without waiting
for the camera to look at the old place again.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .config import MappingConfig
from .room_grid import RoomGrid


class MappingStage:
    def __init__(self, cfg: MappingConfig, up=(0, 0, 1)):
        self.cfg, self.grid = cfg, RoomGrid(cfg, up)
        self.vox: dict[int, object] = {}            # track id -> the voxel model it had last frame
        self.ms: list[float] = []
        self.n_cleared = 0

    def step(self, depth, K, c2w, masks, ids, mem) -> None:
        t = time.perf_counter()
        self._follow(mem)
        self.grid.integrate(depth, K, c2w, masks, [mem.resolve(int(i)) for i in ids])
        if self.grid.dev.type == "cuda":
            import torch
            torch.cuda.synchronize(self.grid.dev)
        self.ms.append(1000 * (time.perf_counter() - t))

    def _follow(self, mem) -> None:
        """Bring the owners in line with the tracker's memory: merged, deleted and moved objects."""
        now = {n.tid: n for n in mem.nodes}
        gone = {}
        for t in self.vox:
            if t not in now:
                r = mem.resolve(t)
                gone[t] = r if r in now else -1
        self.grid.relabel(gone)
        for t, n in now.items():
            if t in self.vox and self.vox[t] is not n.vox:
                self.n_cleared += self.grid.forget_object(t, n.V, 1.5 * max(float(n.vox.s), self.cfg.voxel_m))
        self.vox = {t: n.vox for t, n in now.items()}

    def save(self, out: Path) -> dict:
        """room_grid.npz (3D and 2D), room_map.png -> numbers for the summary."""
        from PIL import Image
        g = self.grid
        info = {"mapping_ms_median": round(float(np.median(self.ms)), 1) if self.ms else None,
                "map_mb": round(g.bytes / 1e6, 1), "map_cells_cleared": self.n_cleared}
        try:
            m = g.flatten()
        except ValueError as e:
            print(f"mapping: {e}", flush=True)
            return info
        np.savez_compressed(out / "room_grid.npz", score=g.score.cpu().numpy(), owner=g.owner.cpu().numpy(),
                            lo=g.lo, voxel_m=g.s, R=g.R, state2d=m.state, owner2d=m.owner, origin2d=m.origin,
                            floor_z=m.floor_z)
        im = Image.fromarray(m.image())
        im.resize((im.width * 4, im.height * 4), Image.NEAREST).save(out / "room_map.png")
        return {**info, "map_free_m2": round(float((m.state == 0).sum()) * g.s ** 2, 1), "floor_z": round(m.floor_z, 3)}
