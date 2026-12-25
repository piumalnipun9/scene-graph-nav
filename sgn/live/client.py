"""The robot as sgn sees it: camera frames with poses, its position, and speed commands."""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from . import protocol


@dataclass
class RobotPose:
    t: float                    # seconds on the robot's clock (simulation time in a simulator)
    p: np.ndarray               # [3] position of the base, in the robot's odometry frame
    R: np.ndarray               # [3, 3] base to odometry frame

    @property
    def yaw(self) -> float:
        return float(np.arctan2(self.R[1, 0], self.R[0, 0]))


@dataclass
class RobotFrame:
    n: int                      # frame counter of the bridge
    t: float
    rgb: np.ndarray             # [H, W, 3] uint8
    depth: np.ndarray           # [H, W] float32 metres, 0 = none
    K: np.ndarray               # [3, 3]
    c2w: np.ndarray             # [4, 4] camera (OpenCV axes) to odometry frame


class Robot:
    """One connection. Use one Robot per thread that needs it (e.g. one for frames, one for driving)."""

    def __init__(self, address: str = "127.0.0.1:5601", timeout: float = 10.0):
        self.sock = protocol.connect(address, timeout)
        self.lock = threading.Lock()

    def _ask(self, **header):
        with self.lock:
            protocol.send(self.sock, header)
            head, arrays = protocol.receive(self.sock)
        if head.get("error"):
            raise RuntimeError(head["error"])
        return head, arrays

    def frame(self, after: int = -1) -> RobotFrame | None:
        """The newest frame whose counter is above `after`; None when there is none within a few seconds."""
        h, a = self._ask(ask="frame", after=after)
        return RobotFrame(h["n"], h["t"], a["rgb"], a["depth"], a["K"], a["c2w"]) if "rgb" in a else None

    def pose(self) -> RobotPose:
        h, a = self._ask(ask="pose")
        return RobotPose(h["t"], a["T"][:3, 3], a["T"][:3, :3])

    def drive(self, forward: float, turn: float, left: float = 0.0) -> RobotPose:
        """Speeds in m/s and rad/s. The bridge stops the robot when no command comes for half a second."""
        h, a = self._ask(ask="drive", v=[float(forward), float(left), float(turn)])
        return RobotPose(h["t"], a["T"][:3, 3], a["T"][:3, :3])

    def stop(self) -> None:
        self.drive(0.0, 0.0)

    def close(self) -> None:
        self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.stop()
        finally:
            self.close()
