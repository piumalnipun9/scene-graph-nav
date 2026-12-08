"""Writing a run's outputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def save_tracks(out: Path, frames, det_frame, track_id, gt_id, labels) -> None:
    """tracks.npz: per detection its source frame, processed-frame index, track id, ground-truth id (-1 = none), label."""
    frames, det_frame = np.asarray(frames), np.asarray(det_frame, int)
    np.savez_compressed(out / "tracks.npz", frame=frames[det_frame] if len(det_frame) else det_frame,
                        frame_index=det_frame, track_id=np.asarray(track_id), gt_id=np.asarray(gt_id),
                        label=np.asarray(labels))


def save_json(path: Path, obj) -> None:
    json.dump(obj, open(path, "w"), indent=1)
