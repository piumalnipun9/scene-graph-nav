# Method: 3D object tracking (sgn/tracking)

Input per frame: RGB, metric depth, camera-to-world pose, intrinsics, object masks. Output: an id per mask that persists
when the object leaves the view and returns, is occluded, or is moved, carried or removed. One stage does what the
original pipeline split over BoT-SORT, instance fusion and a change monitor. Paths below are relative to `sgn/`.


**Per detection** (`perception/features/`)
- DINOv3 ViT-S+/16 object token: `unit(concat(unit(grid 4x4 RoIAlign), unit(mask-weighted mean)))`, image at 672.
- Optional, off: SigLIP so400m embedding of the box crop (+15 % context; `perception.yaml -> siglip`, `tracking.yaml -> sig_weight`).
- 3D: depth back-projected inside the mask, largest cluster, centroid, extent, 256 farthest-point samples.

**Object memory** (`tracking/memory.py`), one node per object
- shape: adaptive voxel grid (at most 512 cells, cells >= 1 cm) of view-cleaned points; centroid and extent (EMA;
  extent only grows); a bank of the last 8 DINOv3 tokens.
- life cycle: *tentative* -> *confirmed* after 2 hits; existence `r` rises with hits (+0.35), falls with misses
  (x0.6); an unmatched confirmed node that should be visible goes *dormant*, a tentative one is deleted.

**Association per frame** (`tracking/association/`)
1. Cues for every (detection, node) pair: projected-shape-in-mask overlap, hull IoU, 3D distance, shape fit
   (mean distance of the detection's points to the node's shape / its spacing), appearance
   `A = cos_DINO` (best over the bank), visibility of the node (depth-tested projection).
2. Score per pair, two forms:
   - *here*: the node is where it was — overlap, distance and fit gates (1 m, fit 1) with appearance;
   - *relocated* (dormant nodes): `0.45 A + 0.3 exp(-fit_aligned) + 0.25 exp(-size_diff)` with `A >= 0.7`,
     aligned fit <= 1, size diff <= 1 (fit after the best yaw + translation alignment).
3. One Hungarian problem over `-log score`, with a private "new object" column per detection at `-log 0.3`.
4. Relocation pass: detections left new vs confirmed or dormant nodes whose old place is empty (A >= 0.62,
   aligned fit <= 1.5, size diff <= 1.5, each detection's 8 best-looking candidates, Hungarian).
5. Presence check: a node that should be visible but was not matched keeps its existence if the image region where
   it should be still looks like it (pooled DINOv3 feature cosine >= 0.5, >= 50 % of its points on the depth surface) and the camera does not see
   through it (at most 50 % of its points with the surface > 5 cm behind them).

**Merging** (`merging.py`, end of each frame)
- *moved objects*: an object moved out of view returns as a new track; when its old node goes dormant (or every
  10 frames) the pair is scored like a relocation (A >= 0.5, aligned fit <= 1, size <= 1) and merged if it beats
  each side's second choice by 0.03. Pairs seen together in one frame are never merged.
- *splits*: two active nodes close relative to their size (<= max(0.5 m, 0.5 x size)), alike (A >= 0.7, size diff
  <= 1.5), with overlapping shapes both ways (fit <= 1.5), never seen with separate masks in one frame, are merged.

Merged ids are rewritten at the end, so each object keeps the id it first got. All thresholds are in `configs/tracking.yaml` (= `tracking/config.py` defaults).

