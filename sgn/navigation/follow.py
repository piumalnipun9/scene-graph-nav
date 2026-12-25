"""Walk along a path: turn towards the next waypoint, drive to it, face the target at the end. No ROS, no clock of its own."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TURN, DRIVE, FACE, DONE, STUCK = "turn", "drive", "face", "done", "stuck"


def wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


@dataclass
class FollowConfig:
    speed: float = 0.5              # m/s
    min_speed: float = 0.2          # the Go2's walking policy hardly moves below this ...
    turn: float = 0.8               # rad/s
    min_turn: float = 0.4           # ... and hardly turns below this
    reach_m: float = 0.15           # a waypoint counts as reached this close
    face_rad: float = 0.10
    realign_rad: float = 0.5        # stop and turn when the heading is further off than this
    stuck_s: float = 15.0           # give up after this long (robot's clock) without getting closer


class Follower:
    """waypoints [n, 2] and the final heading, in one flat frame; step(x, y, yaw, t) -> (forward, turn) speeds."""

    def __init__(self, waypoints: np.ndarray, yaw: float | None = None, cfg: FollowConfig | None = None):
        self.w, self.yaw, self.cfg = np.asarray(waypoints, float)[:, :2], yaw, cfg or FollowConfig()
        self.i = min(1, len(self.w) - 1)            # the first waypoint is where the robot stands
        self.state = TURN
        self._mark = None                           # (what is being done, best error so far, when)

    @property
    def finished(self) -> bool:
        return self.state in (DONE, STUCK)

    def _progress(self, what, err: float, step: float, t: float) -> bool:
        if self._mark is None or self._mark[0] != what or err < self._mark[1] - step:
            self._mark = (what, err, t)
        if t - self._mark[2] > self.cfg.stuck_s:
            self.state = STUCK
        return self.state != STUCK

    def _turn(self, err: float) -> float:
        return float(np.sign(err) * np.clip(1.5 * abs(err), self.cfg.min_turn, self.cfg.turn))

    def step(self, x: float, y: float, yaw: float, t: float) -> tuple[float, float]:
        c = self.cfg
        while self.state in (TURN, DRIVE):
            to = self.w[self.i] - (x, y)
            seg = self.w[self.i] - self.w[self.i - 1] if self.i else to
            last = self.i == len(self.w) - 1
            passed = not last and float(to @ seg) <= 0 and np.hypot(*to) < 2.5 * c.reach_m
            if np.hypot(*to) > c.reach_m and not passed:
                break
            self.i, self.state = (self.i, FACE) if last else (self.i + 1, TURN)
        if self.state == FACE:
            err = 0.0 if self.yaw is None else wrap(self.yaw - yaw)
            if abs(err) < c.face_rad:
                self.state = DONE
            elif self._progress("face", abs(err), 0.05, t):
                return 0.0, self._turn(err)
        if self.finished:
            return 0.0, 0.0
        dist, err = float(np.hypot(*to)), wrap(np.arctan2(to[1], to[0]) - yaw)
        if self.state == TURN and abs(err) < c.face_rad:
            self.state = DRIVE
        elif self.state == DRIVE and abs(err) > c.realign_rad:
            self.state = TURN
        if self.state == TURN:
            return (0.0, self._turn(err)) if self._progress(("turn", self.i), abs(err), 0.05, t) else (0.0, 0.0)
        if not self._progress(("drive", self.i), dist, 0.05, t):
            return 0.0, 0.0
        return float(np.clip(dist, c.min_speed, c.speed) * np.cos(err)), float(np.clip(1.5 * err, -c.turn, c.turn))
