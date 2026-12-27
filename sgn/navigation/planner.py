"""Paths on the room map (sgn/mapping SceneMap): to a point, or to a free spot beside a tracked object.

Free space is the 2D map's free cells further than the robot's radius from every obstacle. Unknown cells are not
entered (through_unknown changes that). Beside an object: the closest reachable spots from which nothing taller stands
between them and the object, tested along a horizontal line at the object's height, so that the far side of a wall does
not count but the edge of the table it stands on does. If no spot passes, the closest one is used, with visible = False.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, label

from .astar import astar, line_cells, shorten
from .config import NavigationConfig

UNKNOWN, FREE, OCCUPIED = -1, 0, 1
MIN_AREA_M2 = 0.5                   # free patches smaller than this are not a place to start from


class NoPath(Exception):
    pass


@dataclass
class Path:
    waypoints: np.ndarray           # [n, 3] world, on the floor; the first is the robot's position
    yaw: float                      # heading at the end, in the levelled frame (towards the target)
    length_m: float
    target_m: float                 # floor distance from the end to the object's nearest cell (or to the point)
    visible: bool                   # nothing taller between the end and the object
    cells: np.ndarray               # [m, 2] the path before shortening
    unseen_start_m: float           # length of the first leg, from the robot's cell to the first free cell


class Planner:
    def __init__(self, room, cfg: NavigationConfig | None = None):
        """room: sgn.mapping.SceneMap: .grid (the 2D map), .object_cells(track), .blocked(height, track)."""
        self.room, self.cfg = room, cfg or NavigationConfig()
        c, m = self.cfg, room.grid
        self.m, self.s = m, m.resolution
        clear = distance_transform_edt(np.pad(m.state != OCCUPIED, 1, constant_values=True))[1:-1, 1:-1] * self.s
        if not (m.state == OCCUPIED).any():
            clear[:] = np.inf
        ok = m.state == FREE if not c.through_unknown else m.state != OCCUPIED
        self.clear = clear
        self.free = ok & (clear > c.robot_radius_m)
        near = np.clip(1 - (clear - c.robot_radius_m) / max(c.margin_m, 1e-6), 0, 1)
        self.cost = 1 + c.margin_weight * near
        self.patch, n = label(self.free)                    # sides only: a diagonal step needs free sides anyway
        size = np.bincount(self.patch.ravel(), minlength=n + 1) * self.s ** 2
        size[0] = 0
        self.big = size[self.patch] >= MIN_AREA_M2

    # ----------------------------------------------------------------------------------------------- start, goals
    def _inside(self, cell) -> bool:
        return bool((np.asarray(cell) >= 0).all() and (np.asarray(cell) < self.m.state.shape).all())

    def _start(self, cell: np.ndarray) -> tuple[int, int]:
        """The robot's cell, or the nearest free one with no known obstacle in between that the robot is not already
        touching (its own cell and the grown rim of an obstacle it stands beside are fine)."""
        if self._inside(cell) and self.free[tuple(cell)]:
            return tuple(int(x) for x in cell)
        idx = np.argwhere(self.free & self.big)
        if len(idx):
            d = np.linalg.norm(idx - cell, axis=1) * self.s
            for k in np.argsort(d, kind="stable"):
                if d[k] > self.cfg.max_snap_m:
                    break
                line = line_cells(cell, idx[k])
                line = line[((line >= 0) & (line < self.m.state.shape)).all(1)]
                if not (self.m.state[tuple(line.T)] == OCCUPIED).any():
                    return tuple(int(x) for x in idx[k])
        raise NoPath(f"no free floor within {self.cfg.max_snap_m} m of the robot")

    def _sees(self, cells: np.ndarray, tid: int, obj: np.ndarray) -> np.ndarray:
        """obj [n, 3]: the object's cells. For each floor cell: is the horizontal line to the object's nearest cell, at
        that cell's height, clear of other things?"""
        near = obj[((cells[:, None, :] - obj[None, :, :2]) ** 2).sum(-1).argmin(1)]
        out = np.ones(len(cells), bool)
        wall = {k: self.room.blocked(k, tid) for k in np.unique(near[:, 2]).tolist()}
        for n, (c, o) in enumerate(zip(cells, near)):
            line = line_cells(c, o[:2])
            line = line[np.abs(line - o[:2]).max(1) > 1]        # the cells touching the object may be what it hangs on
            out[n] = not wall[int(o[2])][line[:, 0], line[:, 1]].any()
        return out

    # ------------------------------------------------------------------------------------------------------ plans
    def to_object(self, start_world, tid: int) -> Path:
        c = self.cfg
        obj = self.room.object_cells(tid)
        if not len(obj):
            raise NoPath(f"track {tid} has no cells in the map")
        start_cell = self.m.to_cell(start_world)
        s = self._start(start_cell)
        foot = np.zeros(self.m.state.shape, bool)
        foot[obj[:, 0], obj[:, 1]] = True
        dist = distance_transform_edt(~foot) * self.s
        spots = np.argwhere((self.patch == self.patch[s]) & (dist <= self.cfg.max_goal_m))
        if not len(spots):
            raise NoPath(f"no reachable floor within {self.cfg.max_goal_m} m of track {tid}")
        d = dist[tuple(spots.T)]
        order = np.argsort(d, kind="stable")
        spots, d, visible, goals = spots[order], d[order], False, None
        for k in range(0, len(spots), 64):                  # closest first
            see = self._sees(spots[k:k + 64], tid, obj)
            if see.any():
                best = d[k + int(np.argmax(see))]
                goals, visible = spots[(d >= best) & (d <= best + self.cfg.goal_slack_m)], True
                goals = goals[self._sees(goals, tid, obj)]
                break
        if goals is None:
            goals = spots[d <= d[0] + self.cfg.goal_slack_m]
        # rather a spot a little further away with room to turn
        roomy = spots[(d <= dist[tuple(goals.T)].min() + c.turn_extra_m) & (self.clear[tuple(spots.T)] >= c.turn_radius_m)]
        if visible and len(roomy):
            roomy = roomy[self._sees(roomy, tid, obj)]
        if len(roomy):
            dr = dist[tuple(roomy.T)]
            goals = roomy[dr <= dr.min() + c.goal_slack_m]
        end_at = lambda e: obj[((obj[:, :2] - e) ** 2).sum(1).argmin(), :2]
        return self._plan(start_world, start_cell, s, goals, end_at, visible)

    def to_point(self, start_world, goal_world) -> Path:
        start_cell, g = self.m.to_cell(start_world), self.m.to_cell(goal_world)
        s = self._start(start_cell)
        idx = np.argwhere(self.patch == self.patch[s])
        d = np.linalg.norm(idx - g, axis=1) * self.s
        if d.min() > self.cfg.max_goal_m:
            raise NoPath(f"no reachable floor within {self.cfg.max_goal_m} m of the goal")
        return self._plan(start_world, start_cell, s, idx[[d.argmin()]], lambda e: g, True)

    def _plan(self, start_world, start_cell, s, goals, target_of, visible) -> Path:
        mask = np.zeros(self.free.shape, bool)
        mask[tuple(goals.T)] = True
        cells = astar(self.free, self.cost, s, mask)
        if cells is None:
            raise NoPath("no path")                         # cannot happen: the goals are in the start's patch
        way = self.m.to_world(shorten(cells, self.free, self.cost))
        first = self.m.on_floor(start_world)
        if tuple(start_cell) == s:
            way = np.vstack([first, way[1:]])
            unseen = 0.0
        else:
            unseen = float(np.linalg.norm(way[0] - first))
            way = np.vstack([first, way])
        t = target_of(cells[-1])
        dx, dy = t - cells[-1]
        return Path(way, float(np.arctan2(dy, dx)), float(np.linalg.norm(np.diff(way, axis=0), axis=1).sum()),
                    float(np.hypot(dx, dy)) * self.s, visible, cells, unseen)
