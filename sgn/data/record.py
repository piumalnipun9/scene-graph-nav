"""Keeps the frames that a live session used, to go through them again (sequence recorded:<dir>)."""
from __future__ import annotations

import queue
import threading
from pathlib import Path

import cv2
import numpy as np

SCALE = 0.0002                  # metres per step of the 16-bit depth: up to 13 m


class Recorder:
    """add() returns at once; a thread writes. If the disk is too slow, tracking waits rather than frames get lost."""

    def __init__(self, path):
        self.dir = Path(path)
        self.dir.mkdir(parents=True)                    # never into an older recording
        self.poses, self.t, self.K, self.error = [], [], None, None
        self.jobs: queue.Queue = queue.Queue(maxsize=200)
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def add(self, rgb: np.ndarray, depth: np.ndarray, c2w: np.ndarray, K: np.ndarray, t: float = np.nan) -> None:
        """t: seconds since the session began, as in live.json's events."""
        if self.error is not None:
            raise RuntimeError(f"recording to {self.dir}: {self.error}")
        self.K = np.array(K)
        self.jobs.put((len(self.poses), rgb, depth))
        self.poses.append(np.array(c2w))
        self.t.append(t)

    def _write(self) -> None:
        while (job := self.jobs.get()) is not None:
            if self.error is not None:
                continue
            i, rgb, depth = job
            d = np.clip(np.round(np.asarray(depth) / SCALE), 0, 65535).astype(np.uint16)
            try:
                if not (cv2.imwrite(str(self.dir / f"{i:06d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 97])
                        and cv2.imwrite(str(self.dir / f"{i:06d}.png"), d, [cv2.IMWRITE_PNG_COMPRESSION, 1])):
                    raise OSError("an image could not be written")
            except (OSError, cv2.error) as e:
                self.error = repr(e)

    def close(self) -> None:
        self.jobs.put(None)
        self.thread.join()
        if self.poses:
            np.savez(self.dir / "poses.npz", c2w=np.stack(self.poses), K=self.K, scale=SCALE, t=np.array(self.t))
