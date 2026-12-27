# sgn — scene graphs of changing indoor scenes

From a posed RGB-D sequence (a robot or phone walking through rooms), build and keep up to date a 3D scene graph:
every object found, given one identity for the whole sequence, followed when it is moved, carried or removed.

Stages (`configs/pipeline.yaml -> stages`):

| stage | package | status |
|---|---|---|
| perception: object masks, DINOv3 / SigLIP embeddings, 3D lifting | `sgn/perception` | done |
| 3D tracking: persistent identities, moved / removed objects | `sgn/tracking` | done |
| room boundary: floor, ceiling and walls as flat surfaces with openings | `sgn/structure` | done |
| room map: 2D floor map from those surfaces and the adaptive voxels | `sgn/mapping` | done |
| relations between objects (on, in, near, mounted_on) | `sgn/relations` | done |
| object names (SmolDAM, from each track's best view) | `sgn/naming` | working; accuracy not evaluated here yet |
| scene graph: objects, relations that hold now, change log | `sgn/scene_graph` | done; misses small moves |
| navigation: A* to a spot beside an object, and walking there | `sgn/navigation` | done; no replanning on the way yet |
| live robot: ROS 2 bridge, Isaac Sim Go2 | `sgn/live`, `ros2` | driving works with a finished map; live mapping later |

Each stage uses only the shared types in `sgn/core` (`Frame`, `Detection`, camera helpers), never another
stage's internals; navigation takes the finished map (`sgn.mapping.SceneMap`).

## Results (tracking)

8 sequences (dynamic Infinigen houses and living rooms, Replica, 3RScan reference + rescan), ground-truth masks:

| method | mean IDF1 | id switches | moved objects kept |
|---|---|---|---|
| **sgn.tracking** | **0.960** | **142** | **0.49** |
| original pipeline: BoT-SORT -> instance fusion -> change monitor | 0.773 | 2270 | 0.27 |

Details: `docs/results.md`. Method: `docs/method.md`. Datasets: `docs/datasets.md`.

## Results (relations)

RelateAnything3D's head on the tracker's DINOv3 map and voxel shapes; 3 Infinigen house episodes, edge F1:

| method | on | mounted_on | near |
|---|---|---|---|
| **sgn.relations** | **72.2** | **69.4** | 6.9 |
| tracker + released RelateAnything | 55.4 | 62.1 | 12.1 |
| original pipeline: geometric rules on fused objects | 50.0 | 52.6 | **28.9** |

Near follows Infinigen's "within 1.5 m" rule, which a learned relation does not. Details: `docs/relations.md`.

## Results (scene graph)

Four dynamic Infinigen episodes, ground-truth masks, graph at the end of the run:

| | |
|---|---|
| objects still there, called present | 108 / 108 |
| objects taken away, called gone | 8 / 12 |
| support edges ("on"), mean F1 | 0.93 |
| moves logged | 5 / 18 |

Most missed moves are short pushes, or objects the tracker gave a new id. Details: `docs/scene_graph.md`.

## Setup

```bash
conda env create -f environment.yml && conda activate sgn      # or: pip install -e ".[segmentation,naming,datasets,dev]"
scripts/download_models.sh                                    # DINOv3 is gated: accept its licence first
```
Run everything from the repository root. Models are read from `models/` and datasets from `data/` (both git-ignored; links work);
change the paths in `configs/perception.yaml` and `configs/pipeline.yaml -> paths`.

Extra needs of two stages (remove a stage from `configs/pipeline.yaml` to run without it):
- **relations:** `relsgg` ([RelateAnything](https://github.com/Maelic/RelateAnything); `pip install -e ".[relations]"`), and the RelateAnything3D head as
  `models/relate3d_head.pt`: `heads/ra3d_stage2_3d.pt` of [piumalnipun/RelateAnything3D](https://huggingface.co/piumalnipun/RelateAnything3D)
  (`download_models.sh` fetches it).
- **naming:** a checkout of [SmolDAM](https://github.com/piumalnipun9/SmolDAM) in `models/SmolDAM` (`download_models.sh` makes it).

## Running

```bash
python main.py --source living_room_s0_ep005 --stride 3 --out outputs/run                 # ground-truth masks
python main.py --source replica:office_4 --stride 10 --segmentation panoptic --out ...     # Mask2Former masks
python main.py --source video:<dir> --segmentation yoloe_sam2 --out ...                    # a phone video
python main.py --cache <cache.npz> --out ...                                               # tracking only

python -m sgn.scene_graph.show outputs/run --find "green book"            # where it is, what happened to it (docs/scene_graph.md)
python -m sgn.navigation.plan outputs/run --to "black books"              # a path in a finished run's map (docs/navigation.md)
python -m sgn.live.go_to outputs/run --to 12 --replica room_2            # walk there, in Isaac Sim (docs/live.md)

python scripts/build_cache.py <sequences> --stride 3                    # perception once, for benchmarks
python -m eval.benchmarks.tracking                                      # the 8-sequence benchmark (SGN_CACHE)
python -m tests.unit.test_tracking && python -m tests.unit.test_core    # or: pytest tests/unit
python -m tests.regression.test_reproduction all                        # same ids as the evaluated configuration
```

Outputs: `tracks.npz` (track id per detection), `memory_events.json` (confirmed / dormant / revived / merged /
deleted), `summary.json` (counts, timing, identity metrics when there is ground truth), `relations.json` (on / in /
near / mounted_on edges between tracks; relations stage, see `docs/relations.md`), `names.json` (a phrase per track, its
confidence and the frame it was named from; naming stage), `room_map.npz` / `.png` (the 2D floor map and what stands on
it; mapping stage, see `docs/mapping.md`), `structure.json` / `.ply` / `.png` (floor, ceiling and walls as flat surfaces with doors, mesh,
floor plan; structure stage, see `docs/structure.md`), `scene_graph.json` / `.txt` / `.png` (the graph; `docs/scene_graph.md`).

Speed: with all stages about 1.4 frames per second on one 16 GB GPU (150 frames of an Infinigen living room,
5-7 objects in view); `summary.json` has `fps` and the time per stage. Not real time yet.

As a library:

```python
from sgn.tracking import Tracker, load_config
trk = Tracker(load_config("configs/tracking.yaml"))
for frame, detections in stream:          # sgn.core.structures.Frame / Detection, from sgn.perception.pipeline
    ids = trk.step(frame, detections)
```

## Layout

```
main.py                     full pipeline (stages from configs/pipeline.yaml)
configs/                    pipeline.yaml, perception.yaml, tracking.yaml, relations.yaml, naming.yaml, structure.yaml, mapping.yaml, scene_graph.yaml, navigation.yaml
sgn/
  core/                     structures.py (Frame, Detection), camera.py, registry.py
  data/                     base.py (interface, open_sequence), infinigen.py, replica.py, rscan.py, video.py, cache.py
  perception/
    segmentation/           gt.py, yoloe.py (+ SAM2), panoptic.py (Mask2Former)
    features/               dino.py, siglip.py, tokens.py, lifting.py
    pipeline.py             Perception: masks -> Frame + Detections
  tracking/                 tracker.py, memory.py, merging.py, config.py, association/, geometry/
  structure/                structure.py, surface.py: floor, ceiling and walls as flat surfaces with openings; mesh export
  relations/                stage.py (pipeline stage), infer.py, model.py, geometry3d.py, graph.py
  naming/                   stage.py (pipeline stage), namer.py (SmolDAM), views.py, text.py
  mapping/                  scene_map.py: SceneMapper (pipeline stage), SceneMap (for planners); grid2d.py
  navigation/               plan.py (command line), planner.py, astar.py, follow.py (walks a path)
  live/                     client.py (Robot), go_to.py (command line), protocol.py
  scene_graph/              stage.py (pipeline stage), graph.py (the graph and its questions), show.py (command line), draw.py
  utils/                    io.py, timing.py
eval/
  metrics/tracking.py       IDF1, switches, moved_kept, decision accuracies
  benchmarks/               tracking.py (8-sequence suite), structure.py (walls), maps.py (map and paths), detector.py, scene_graph.py
  baselines/                original_pipeline.py (BoT-SORT + fusion + monitor), compare.py, voxel_grid.py (the 5 cm grid used before)
ros2/                       sgn_bridge.py (runs on the ROS side), fake_robot.py (for checks)
scripts/                    build_cache.py, download_models.sh, sim.sh (Isaac Sim)
tests/                      unit/ (no data, no GPU), regression/ (reproduction, extraction), ros2/ (bridge)
docs/                       method.md, datasets.md, results.md, relations.md, structure.md, mapping.md, scene_graph.md, navigation.md, live.md
```

## Licence

AGPL-3.0 (`LICENSE`), as [RelateAnything3D](https://github.com/piumalnipun9/RelateAnything3D), whose inference code is `sgn/relations`.
Models and datasets keep their own licences: DINOv3 is under Meta's DINOv3 licence, and the SmolDAM weights are MIT but were trained
on noncommercially licensed data (see its model card).
