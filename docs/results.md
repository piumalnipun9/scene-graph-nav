# Results

8 sequences: 2 dynamic Infinigen houses, 2 dynamic living rooms (objects moved, carried, removed), 2 Replica rooms
(static), 2 3RScan reference + rescan pairs (real, objects moved between captures). Ground-truth masks, every 3rd
frame (Infinigen) / 10th (Replica, 3RScan). Same detections, frames, depth and poses for every method.

| method | mean IDF1 | id switches | moved objects kept |
|---|---|---|---|
| **sgn.tracking** | **0.960** | **142** | **0.49** |
| original pipeline: BoT-SORT -> instance fusion -> change monitor | 0.773 | 2270 | 0.27 |
| same, BoT-SORT settings for sparse frames | 0.721 | 2521 | 0.24 |
| BoT-SORT ids alone | 0.332 | 6364 | – |

The tracker run from the detection caches gives exactly the ids the evaluated configuration gave
(`tests/regression/test_reproduction.py`; all 8 sequences, 24,048 detections). The full live pipeline (features extracted on the
fly) on `living_room_s0_ep005`: IDF1 0.975, 5 switches (cached: 0.990, 2). Tokens, SigLIP and feature maps are the same;
the caches were built with an earlier version of the 3D lifting, whose centroids differ by 1-2 cm.

On only the detections the original pipeline's fusion keeps (6 sequences): sgn.tracking 0.945 / 72 switches, original pipeline
0.813 / 232. *moved objects kept*: share of a moved object's detections after the move that keep its earlier id.


Reproduce: `python -m eval.benchmarks.tracking` (needs the caches; `SGN_CACHE`), and for the baseline
`eval/baselines/original_pipeline.py` + `eval/baselines/compare.py`.

## With a detector's masks

The numbers above use ground-truth masks: they measure the tracker alone. With YOLOE's own masks, on the same frames
(3 Infinigen living-room episodes of one room, 1 Infinigen house, 2 Replica rooms; every 6th / 9th / 20th frame), means and sums over the six:

| masks | mean IDF1 | objects found | background nodes | extra nodes on an object |
|---|---|---|---|---|
| ground truth | 0.988 | – | – | – |
| YOLOE | 0.899 | 196 / 226 | 209 | 69 |
| YOLOE, masks over 40 % of the image dropped (`max_share: 0.4`) | 0.899 | 201 / 226 | 175 | 70 |
| the same, room-type labels ("living space", "bathroom", ...) dropped too | 0.900 | 204 / 226 | 139 | 80 |
| **YOLOE, wall / floor / ceiling check on DINOv3 features** (in the pipeline, [structure.md](structure.md)) | 0.904 | 203 / 226 | see below | 81 |

- IDF1 counts only masks that show an annotated object, so it cannot see background nodes; they are counted separately.
  Background includes real things the ground truth calls structure or leaves undefined (sockets, mats, Replica's "undefined").
- Nodes that are wall, floor or ceiling: 129 with all YOLOE masks, 95 with the size limit, 20 with the DINOv3 check (each room
  scored by a classifier trained on the others). It rejects 1.7 % of the object masks: flat things such as ceiling lights,
  mirrors and pictures.
- No mask of an annotated object was over 40 % of the image in these six. A camera very close to a large object was not covered.
- Most extra nodes seen in ep005 and office_4 are parts (a cushion or seat of a sofa), not second copies of the whole.

Reproduce: `python -m eval.benchmarks.detector cache <sequence> --stride 6 --out <dir>`, then `... detector run <dir>/*.npz --max_share 0.4`.
