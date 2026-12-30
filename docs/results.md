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

## Moved and removed objects: is the old place empty?

A moved object gets its old id back only after the tracker has seen that its old place is empty. The presence check used to ask whether
the object's points lie within 10 cm of the observed surface; a small object taken off a shelf still passes, the shelf is that close.
Now an object whose points are mostly (> `presence.behind` = 50 %) seen through, to a surface more than 5 cm behind them, is not there.
Same tracker otherwise; *kept*: most detections after the move carry the old id.

| | moved objects kept, before | after | removed objects noticed, before | after |
|---|---|---|---|---|
| 8 simulated episodes, true masks | 18 / 43 | **21 / 43** | 8 / 17 | **12 / 17** |
| 11 3RScan reference + rescan pairs, true masks | 21 / 31 | 22 / 31 | 7 / 18 | 7 / 18 |
| 4 simulated episodes, YOLOE masks | 4 / 11 | 6 / 11 | 6 / 8 | 6 / 8 |

- No unmoved object was lost in any of them (0 of 477 with true masks, 0 of 180 with YOLOE masks, all sequences), and no moved object took another object's id.
- With 0.3 instead of 0.5 the counts are the same, but one moved object takes a wrong id. Chosen on these same sequences.
- In single looks at a place in the simulated episodes, the share seen through tells "gone" from "still there" almost perfectly (area under the
  curve > 0.99); on 3RScan it is 0.78, and the DINOv3 cosine alone 0.56 to 0.79. The full 42 x 42 feature map adds little to it.
- What still fails in the simulated episodes (22): the shape or size check once the old place is known to be empty (8), the old place never
  in sight again (6), the old id taken by a similar object (4), too few looks at it (3), no clear winner (1).

## Moved objects: which old object is it?

Once the old place is known to be empty, the new track has to be matched to the old node. The earlier rule compared the best pair of
the last 8 views and asked if the new view lies on the old shape. It failed when the object was seen from another side, and it merged
different objects as often as right ones. `rematch.py` keeps different-looking views of an object's whole life, compares only the parts both
shapes show, in both directions, and asks for a clear winner. 26 sequences, moved or carried objects only
(counted a little differently from the table above):

| | moved kept, before | after | right / wrong merges, before | after | removed noticed | mean IDF1 |
|---|---|---|---|---|---|---|
| 8 simulated episodes, true masks | 19 / 42 | **25 / 42** | 9 / 9 | **14 / 6** | 12 -> 13 of 17 | 0.984 -> 0.990 |
| 11 3RScan reference + rescan pairs, true masks | 22 / 31 | **24 / 31** | 0 / 2 | **3 / 0** | 7 of 18 | 0.846 -> 0.857 |
| 7 sequences, YOLOE masks | 6 / 11 | 6 / 11 | 0 / 0 | 1 / 0 | 6 of 8 | 0.892 -> 0.896 |

- No unmoved object was lost, and no moved object took another object's id.
- Not waiting for the old place to be seen empty keeps more (27 of 42) but makes 34 wrong merges instead of 6 to 9: look-alikes. Not used.
- Chosen on these same sequences. A limit of 0.66 keeps 21 of 42, 0.58 keeps 26 but gives removed objects' ids away (7 of 17
  noticed); margin 0.03, 3 views or stricter shape and size change at most one object in each set.
- Time, alone on the GPU: about 1 ms per comparison (every 10 frames), at most 51 ms.

## Copies and pieces on the robot's camera

One run in Isaac Sim (`room_2`, no map at the start, 1,090 frames), every node given to the real object that most of its masks show
(`eval/benchmarks/copies.py`). A *copy* lies on the object's main node with at least half of its voxels, a *piece* elsewhere on the object.

| `room_2` | frames | nodes | real objects with a node | copies | pieces |
|---|---|---|---|---|---|
| dataset's video, every 20th frame | 100 | 36 | 29 | 3 | 1 |
| robot | 1,090 | 81 | 36 | 24 | 12 |

- Checks of `same_place_merge` that fail for the 24 copies: shape 22, size 15, distance 5, seen apart 4, looks 3. The shape has to fit
  both ways, and a fragment does not cover the whole.
- 17 of the 24 were seen in the same frame as the main node: the detector drew two masks on one object. Merging the nodes alone would
  not last, the next frame has two masks again.
- Letting a smaller node merge into the one it lies on is not enough to go by: with 80 % of it on the other and looks >= 0.7 it finds 23
  pairs of one object and 32 of different ones (bowl or wall and shelf, vase and plate).

Reproduce: `python -m sgn.live.run --record <dir> ...`, `python -m eval.benchmarks.detector cache recorded:<dir>@room_2 --stride 1 --as_live
--out <cache>`, `python -m eval.benchmarks.copies <cache>/*.npz --show 40`.

## Without SigLIP (the default since the real-time loop)

SigLIP was half of the appearance score and took 120 to 250 ms a frame. DINOv3 only, 8 sequences with their own masks and 6 runs with
YOLOE masks (objects only, `eval/benchmarks/detector.py`):

| appearance | IDF1 | switches | moved kept | IDF1, YOLOE masks |
|---|---|---|---|---|
| DINOv3 + SigLIP | 0.960 | 142 | 0.49 | 0.903 |
| DINOv3, same thresholds | 0.948 | 137 | 0.39 | 0.901 |
| **DINOv3, appearance thresholds 0.10 lower** | **0.952** | **137** | **0.42** | **0.900** |
| DINOv3, thresholds 0.05 lower / higher | 0.951 / 0.940 | 138 / 141 | 0.39 / 0.36 | 0.900 / 0.901 |

With the see-through test of the presence check: IDF1 0.957, 140 switches, moved kept 0.47. With the new match for moved objects too
(both above), the default now: 0.959, 137, 0.54.

The thresholds were chosen on these same sequences. Most of the loss is one 3RScan rescan (0.821 to 0.783). The other tables on
this page are from the version with SigLIP; `tests/regression/tracking_with_siglip.yaml` holds its settings.
