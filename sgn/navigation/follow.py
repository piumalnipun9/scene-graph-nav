"""Walk along a path and stay on it, then face the target. No ROS, no clock of its own.

The robot heads for a point a little further along the path and steps sideways towards the line. A walking robot drifts,
most of all while it turns on the spot (the Go2 in Isaac Sim: up to half a metre), so it also holds its place then.
"""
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
    turn: float = 0.5               # rad/s; the Go2 rolls when it turns fast or the turn rate jumps, and can fall
    min_turn: float = 0.4           # ... and hardly turns below this
    accel: float = 1.0              # m/s2: speeds change no faster than this ...
    turn_accel: float = 1.0         # rad/s2 ... nor turn rates faster than this
    side: float = 0.3               # m/s, most speed used to get back to the line
    side_gain: float = 1.5          # m/s per metre off the line
    slack_m: float = 0.05           # this far off the line is fine
    ahead_m: float = 0.35           # look this far along the path
    slow_off_m: float = 0.25        # this far off the line, only get back to it
    reach_m: float = 0.15           # the end counts as reached this close
    face_rad: float = 0.10
    align_rad: float = 0.25         # start driving when the heading is this close ...
    realign_rad: float = 0.6        # ... stop and turn when it is further off than this
    stuck_s: float = 15.0           # give up after this long (robot's clock) without getting closer
    turn_stuck_s: float = 5.0       # the same for the last turn on the spot: something is in the way of its legs


class Follower:
    """waypoints [n, 2] and the final heading, in one flat frame; step(x, y, yaw, t) -> (forward, left, turn) speeds."""

    def __init__(self, waypoints: np.ndarray, yaw: float | None = None, cfg: FollowConfig | None = None):
        w = np.asarray(waypoints, float)[:, :2]
        self.w = w[np.r_[True, np.linalg.norm(np.diff(w, axis=0), axis=1) > 1e-6]]
        self.at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.w, axis=0), axis=1))]      # metres along the path
        self.yaw, self.cfg = yaw, cfg or FollowConfig()
        self.s = 0.0                                # how far along the path the robot is; never goes back
        self.state = TURN
        self._mark = None                           # (what is being done, best error so far, when)
        self._sent, self._t = np.zeros(3), None     # last speeds, and when

    @property
    def finished(self) -> bool:
        return self.state in (DONE, STUCK)

    def point(self, s: float) -> np.ndarray:
        return np.array([np.interp(s, self.at, self.w[:, k]) for k in (0, 1)])

    def _advance(self, p: np.ndarray) -> None:
        """Nearest place on the path, at most a short way ahead: a path that comes back past itself is not cut short."""
        s = np.linspace(self.s, min(self.s + 2 * self.cfg.ahead_m, self.at[-1]), 29)
        q = np.stack([np.interp(s, self.at, self.w[:, k]) for k in (0, 1)], 1)
        self.s = float(s[np.linalg.norm(q - p, axis=1).argmin()])

    def _progress(self, what, err: float, step: float, t: float, most: float) -> bool:
        if self._mark is None or self._mark[0] != what or err < self._mark[1] - step:
            self._mark = (what, err, t)
        if t - self._mark[2] > most:
            self.state = STUCK
        return self.state != STUCK

    def _turn(self, err: float) -> float:
        return float(np.sign(err) * np.clip(1.5 * abs(err), self.cfg.min_turn, self.cfg.turn))

    def _back(self, off: np.ndarray) -> np.ndarray:
        """Velocity towards the line; off: from the robot to its place on it."""
        d = float(np.hypot(*off))
        return off / d * min(self.cfg.side, self.cfg.side_gain * d) if d > self.cfg.slack_m else np.zeros(2)

    def step(self, x: float, y: float, yaw: float, t: float) -> tuple[float, float, float]:
        want = np.array(self._want(x, y, yaw, t))
        dt = 0.05 if self._t is None else min(max(t - self._t, 0.0), 0.2)
        most = dt * np.array([self.cfg.accel, self.cfg.accel, self.cfg.turn_accel])
        self._sent = want if self.finished else self._sent + np.clip(want - self._sent, -most, most)
        self._t = t
        return tuple(float(v) for v in self._sent)

    def _want(self, x: float, y: float, yaw: float, t: float) -> tuple[float, float, float]:
        c, p = self.cfg, np.array([x, y], float)
        if self.finished:
            return 0.0, 0.0, 0.0
        ax, side = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
        end = float(np.hypot(*(self.w[-1] - p)))
        if self.state != FACE:
            self._advance(p)
            if end <= c.reach_m and self.at[-1] - self.s <= 2 * c.reach_m:
                self.state = FACE
        if self.state == FACE:
            err = 0.0 if self.yaw is None else wrap(self.yaw - yaw)
            if abs(err) < c.face_rad:
                self.state = DONE
                return 0.0, 0.0, 0.0
            if not self._progress("face", abs(err), 0.05, t, c.turn_stuck_s):
                return 0.0, 0.0, 0.0
            v = self._back(self.w[-1] - p)
            return float(v @ ax), float(v @ side), self._turn(err)
        off = self.point(self.s) - p
        aim = self.point(min(self.s + c.ahead_m, self.at[-1])) - p
        err = wrap(np.arctan2(aim[1], aim[0]) - yaw)
        if self.state == TURN and abs(err) < c.align_rad:
            self.state = DRIVE
        elif self.state == DRIVE and abs(err) > c.realign_rad:
            self.state = TURN
        left = self.at[-1] - self.s
        if not self._progress("path", left + end + (abs(err) if self.state == TURN else 0.0), 0.05, t, c.stuck_s):
            return 0.0, 0.0, 0.0
        v = self._back(off)
        if self.state == TURN:
            return float(v @ ax), float(v @ side), self._turn(err)
        go = max(c.min_speed, min(c.speed, left + 0.1) * float(np.clip(1.5 - np.hypot(*off) / c.slow_off_m, 0, 1)))
        return go * float(np.cos(err)), float(v @ side), float(np.clip(1.5 * err, -c.turn, c.turn))
