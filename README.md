# sgn — scene graphs of changing indoor scenes

From a posed RGB-D sequence (a robot or phone walking through rooms), build and keep up to date a 3D scene graph:
every object found, given one identity for the whole sequence, followed when it is moved, carried or removed.

Stages (`configs/pipeline.yaml -> stages`):

| stage | package | status |
|---|---|---|
| perception: object masks, DINOv3 / SigLIP embeddings, 3D lifting | `sgn/perception` | done |
| 3D tracking: persistent identities, moved / removed objects | `sgn/tracking` | done |
| relations between objects | `sgn/relations` | next |
| object names | `sgn/naming` | next |
| scene graph (nodes, edges, change log) | `sgn/scene_graph` | later |
| navigation | `sgn/navigation` | later |

Each stage uses only the shared types in `sgn/core` (`Frame`, `Detection`, camera helpers), never another
stage's internals.

## Results (tracking)

8 sequences (dynamic Infinigen houses and living rooms, Replica, 3RScan reference + rescan), ground-truth masks:

| method | mean IDF1 | id switches | moved objects kept |
|---|---|---|---|
| **sgn.tracking** | **0.960** | **142** | **0.49** |
| original pipeline: BoT-SORT -> instance fusion -> change monitor | 0.773 | 2270 | 0.27 |

Details: `docs/results.md`. Method: `docs/method.md`. Datasets: `docs/datasets.md`.

## Setup

```bash
conda env create -f environment.yml && conda activate sgn      # or: pip install -e ".[segmentation,datasets,dev]"
scripts/download_models.sh                                    # DINOv3 is gated: accept its licence first
```
Model and dataset paths: `configs/perception.yaml`, `configs/pipeline.yaml -> paths`.

## Running

```bash
python main.py --source living_room_s0_ep005 --stride 3 --out outputs/run                 # ground-truth masks
python main.py --source replica:office_4 --stride 10 --segmentation panoptic --out ...     # Mask2Former masks
python main.py --source video:<dir> --segmentation yoloe_sam2 --out ...                    # a phone video
python main.py --cache <cache.npz> --out ...                                               # tracking only

python scripts/build_cache.py <sequences> --stride 3                    # perception once, for benchmarks
python -m eval.benchmarks.tracking                                      # the 8-sequence benchmark (SGN_CACHE)
python -m tests.unit.test_tracking && python -m tests.unit.test_core    # or: pytest tests/unit
python -m tests.regression.test_reproduction all                        # same ids as the evaluated configuration
```

Outputs: `tracks.npz` (track id per detection), `memory_events.json` (confirmed / dormant / revived / merged /
deleted), `summary.json` (counts, timing, identity metrics when there is ground truth).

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
configs/                    pipeline.yaml, perception.yaml, tracking.yaml
sgn/
  core/                     structures.py (Frame, Detection), camera.py, registry.py
  data/                     base.py (interface, open_sequence), infinigen.py, replica.py, rscan.py, video.py, cache.py
  perception/
    segmentation/           gt.py, yoloe.py (+ SAM2), panoptic.py (Mask2Former)
    features/               dino.py, siglip.py, tokens.py, lifting.py
    pipeline.py             Perception: masks -> Frame + Detections
  tracking/                 tracker.py, memory.py, merging.py, config.py, association/, geometry/
  relations/ naming/ scene_graph/ navigation/     (to come)
  utils/                    io.py, timing.py
eval/
  metrics/tracking.py       IDF1, switches, moved_kept, decision accuracies
  benchmarks/tracking.py    8-sequence suite
  baselines/                original_pipeline.py (BoT-SORT + fusion + monitor), compare.py
scripts/                    build_cache.py, download_models.sh
tests/                      unit/ (no data, no GPU), regression/ (reproduction, extraction)
docs/                       method.md, datasets.md, results.md
```
