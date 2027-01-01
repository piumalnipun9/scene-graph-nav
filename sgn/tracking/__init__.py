"""3D object tracking: persistent identities for the objects of a posed RGB-D sequence (docs/method.md).

    from sgn.tracking import Tracker, load_config
    trk = Tracker(load_config("configs/tracking.yaml"))
    ids = trk.step(frame, detections)            # per frame
    final = trk.final_ids(all_ids)               # after merges
"""
from .config import TrackerConfig, load_config, suit_masks
from .tracker import Tracker, prepare, track_sequence

__all__ = ["Tracker", "TrackerConfig", "load_config", "prepare", "suit_masks", "track_sequence"]
