# Datasets

Every reader (`sgn/data/`) gives the same interface (`sgn/data/base.py`); sequences are opened by name.

| name | reader | what | ground truth |
|---|---|---|---|
| `<ROOM>_epNNN` | `infinigen.py` | dynamic Infinigen episodes: a camera walk while objects are moved, carried or removed | instance maps, per-state scene graphs, change events |
| `det:<episode>[@<masks>]` | `infinigen.py` | the same frames with saved detector masks (`<det>/<episode>/masks_<masks>.npz`) | ids by >= 50 % overlap with ground truth (scoring only) |
| `replica:<scene>` | `replica.py` | Replica, NICE-SLAM renders, static | instance ids from the habitat semantic mesh |
| `3rscan:<ref>[+<rescan>]` | `rscan.py` | 3RScan real RGB-D; reference then aligned rescan | instance ids from the annotated mesh; moved / removed objects as events |
| `video:<dir>[@<masks>]` | `video.py` | a prepared phone video (`rgb/ depth/ K.npy poses.npy frames.json masks*.npz`) | none |

Locations: `configs/pipeline.yaml -> paths`, or `SGN_DYNAMIC_ROOT`, `SGN_REPLICA_ROOT`, `SGN_RSCAN_ROOT`, `SGN_DET_ROOT`,
`SGN_VIDEO_ROOT`. Detection caches (`sgn/data/cache.py`, made by `scripts/build_cache.py`): `SGN_CACHE`.

Change events: `[{"frame": f, "type": "move" | "carry" | "remove", "objects": [ids]}]`, frame numbers of the sequence.
