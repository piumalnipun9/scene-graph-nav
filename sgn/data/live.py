"""A robot's camera as a sequence without an end: read(i) waits for a new image and takes the newest one."""
from __future__ import annotations

import sys
import time

import numpy as np

from ..live.client import Robot

QUIET_S = 30.0                          # no image for this long: give up


class LiveSequence:
    """live:<host>:<port>. Frames are read once, in order. One that comes while perception is busy is passed over."""

    def __init__(self, address: str):
        self.name, self.events, self.up = f"live:{address}", [], (0, 0, 1)      # odometry frames are level
        self.robot = Robot(address)
        self.n_frames = sys.maxsize
        self.i, self.last, self.f = None, -1, None
        self._take()
        self.K, (self.H, self.W) = self.f.K, self.f.depth.shape

    def _take(self) -> None:
        t0 = time.monotonic()
        while (f := self.robot.frame(self.last)) is None:
            if time.monotonic() - t0 > QUIET_S:
                raise RuntimeError(f"{self.name}: no image for {QUIET_S:.0f} s")
        self.arrived = time.perf_counter()
        self.f, self.last = f, f.n

    def _at(self, i: int):
        if i != self.i:
            if self.i is not None:                      # the first one read is the one that is here
                self._take()
            self.i = i
        return self.f

    def rgb(self, i):
        return np.ascontiguousarray(self._at(i).rgb)

    def depth(self, i):
        return self._at(i).depth

    def pose(self, i):
        return self._at(i).c2w
