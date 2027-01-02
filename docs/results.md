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

## One object, one node: SAM 2 masks and joining pieces

Three steps against copies and pieces: (1) of two masks that cover the same pixels (IoU >= 0.6) the surer one stays; (2) nodes that fill
the same space and look alike are joined, also when both were seen in one image now and then; (3) a node whose mask keeps lying inside the
mask of a larger object, and whose voxels lie on it, becomes part of it (`sgn/tracking/parts.py`). SAM 2 hiera-large outlines YOLOE's boxes.

Settings were chosen on 7 sequences; the 8 others were run once, at the end. Sums; IDF1 is the mean:

| 8 sequences not used for the settings | nodes | real objects with a node | copies | pieces | mixed nodes | IDF1 |
|---|---|---|---|---|---|---|
| YOLOE masks, before | 558 | 265 | 87 | 22 | 14 | 0.909 |
| SAM 2 large, before | 558 | 275 | 85 | 14 | 8 | 0.934 |
| **SAM 2 large, the three steps** | 482 | 274 | 42 | 14 | 13 | 0.954 |
| SAM 2 tiny, before | 559 | 273 | 83 | 19 | 13 | 0.931 |
| SAM 2 tiny, the three steps | 485 | 269 | 49 | 13 | 19 | 0.933 |

| 7 sequences used for the settings | nodes | real objects with a node | copies | pieces | mixed nodes | IDF1 |
|---|---|---|---|---|---|---|
| YOLOE masks, before | 469 | 221 | 82 | 29 | 7 | 0.897 |
| YOLOE masks, step 2 only | 407 | 212 | 58 | 19 | 14 | 0.906 |
| SAM 2 large, step 1 only | 460 | 237 | 80 | 22 | 10 | 0.910 |
| SAM 2 large, steps 2 and 3 only | 392 | 236 | 43 | 9 | 9 | 0.937 |
| **SAM 2 large, the three steps** | 390 | 237 | 40 | 11 | 9 | 0.929 |

- SAM 2 alone does not reduce copies. Its masks make the inside test safe; with YOLOE's own masks different objects were joined (9 real
  objects lost with step 2 alone; 18 with all three, 224 -> 206), so `suit_masks` turns the joining off for them.
- On the held-out 8 the steps are not free: 3 objects lost their node and 2 others gained one; 5 more nodes are mixed (two objects in one).
- Step 1 hardly changes the sums once 2 and 3 are on.
- The tuning sequences share rooms with the held-out ones in part (other episodes of one living room, another version of one house).
- Ground-truth masks (the 8 benchmark sequences): IDF1 0.959 -> 0.964, switches 137 -> 110, moved kept 0.54 -> 0.53.

Speed of the whole live loop (`configs/realtime.yaml`, recorded robot run, 218 images, two shared GPUs, busy machine, one run each):

| masks | images per s | nodes in the graph |
|---|---|---|
| YOLOE | 6.9 | 72 |
| YOLOE + SAM 2 tiny | 4.3 | 59 |
| **YOLOE + SAM 2 large, half precision** (the default of the live loop) | 3.5 | 58 |

Not added: dropping nodes that lie flat on a known wall, floor or ceiling. In 5 sequences 67 nodes show no annotated object, but few are
wall: most are doors, windows, blinds, sockets, rugs. "At least 70 % within 10 cm of a surface and room score >= -2" finds 7 of the 67, and
those are doors, blinds and the like, which should stay. The pieces of bare
wall that lie flat (-2.5, -2.7) score like a clock or a lamp on the wall (-2.2, -2.6), so no limit separates them.

### Stray outlines held back

What was left over: outlines seen a few times only (a cushion, a cabinet door), which lie on their object but fail the joining rules: the
shape must fit both ways, they were seen in the same image, or a cushion does not look like the whole couch. Three changes:
(1) `Parts.held`: a node detected at most 6 times that lies on a larger object stays out of the graph, if it is at least a quarter of its
size or once lay inside its mask. Tracking is not touched, and it appears once it is seen more often. (2) A node never seen in one image
with the larger one it lies on, and alike, joins it. (3) A last look after the last frame. Sums; IDF1 is the mean:

| | nodes | real objects with a node | copies | pieces | mixed | IDF1 |
|---|---|---|---|---|---|---|
| held-out 8, before | 478 | 272 | 40 | 14 | 13 | 0.955 |
| **held-out 8, now** | 440 | 269 | 22 | 10 | 13 | 0.955 |
| held-out 8, only nodes seen 3+ times instead | 416 | 254 | 23 | 10 | 13 | 0.955 |
| 4 sequences not used before, before | 220 | 131 | 25 | 8 | 4 | 0.920 |
| **4 sequences not used before, now** | 207 | 130 | 17 | 6 | 4 | 0.920 |
| house_s7003 at every 3rd image, before | 181 | 125 | 20 | 4 | 11 | 0.897 |
| house_s7003 at every 3rd image, now | 161 | 118 | 9 | 5 | 10 | 0.891 |

- Settings chosen on the tuning sequences. The held-out 8 were not fully unseen here: their remaining copies were looked at to find the
  causes, and an earlier version of the rule was run on them and on the 4 others.
- Without the size condition the rule hid real things: books and ornaments on shelves, 24 of 125 in the dense house. They are small next
  to what they lie on; stray outlines are mostly not.
- Not all that is counted as a copy is one: of the 27 extra nodes in the five held-out Replica rooms before this, about 11 are things the
  ground truth does not label apart (a webcam on a screen, things on a table, two side tables).
- Tried and dropped: joining a piece more easily if the two look alike on average. It joined different objects on the robot run.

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
(both above): 0.959, 137, 0.54. With joined pieces as well: 0.964, 110, 0.53; with the last look and fragments (below "Stray outlines"), the default now: 0.966, 105, 0.53.

The thresholds were chosen on these same sequences. Most of the loss is one 3RScan rescan (0.821 to 0.783). The other tables on
this page are from the version with SigLIP; `tests/regression/tracking_with_siglip.yaml` holds its settings.
