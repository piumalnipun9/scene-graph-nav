# Room boundary (`sgn/structure`)

Floor, ceiling and walls as flat surfaces with outlines, found from depth. Object detectors do not give usable walls, but
"picture mounted on wall" needs one, and so does a map of the room. Both take them from here, with the same ids.

![Floor plan of house_s7003_ep000: walls dark, doors green, other openings blue, floor seen light](img/structure_house.png)

**One surface** is a plane plus a small 2D image on it, 5 cm per cell: *surface*, *opening* (the camera saw through it) or
*not seen*. Not seen never counts as open.

**Per frame** (depth at 1/4 resolution, without the pixels object masks cover):
1. up / down facing points at the floor / ceiling height go to the floor / ceiling;
2. vertical points join the wall whose plane they lie on; the rest is searched for new vertical planes, at any angle;
3. wall cells with points gain score, cells inside a wall's outline that the camera sees 15 cm behind lose it;
4. pieces that meet on one plane are joined (`resolve()` follows the ids); pieces more than 1.5 m apart stay two walls.

A piece counts as a wall when it covers 0.5 m² and reaches 1.8 m or the ceiling. If the camera never looks that high: when it
is 1 m wide and the camera never saw over its top.

**Detector masks.** YOLOE also outlines pieces of wall, as "living space" or "hospital". They would become objects and hide
the wall. A linear classifier on each mask's mean DINOv3 feature (already computed) drops them: `sgn/perception/boundary.py`,
trained by `scripts/train_boundary.py`.

**Outputs:** `structure.json` (planes, sizes, openings), `.npz` (the images), `.ply` (mesh), `.png` (floor plan).

## Check

`python -m eval.benchmarks.structure <sequences> --old`, ground-truth object masks, depth and poses. *found*: ground-truth
wall points within 7.5 cm of a wall; *real*: wall cells that are wall, door or window in the ground truth.

| sequence | walls | found | real | plane error | old finder: walls / found / real |
|---|---|---|---|---|---|
| living_room_s0_ep005 | 26 | 99.2 % | 98.1 % | 0.1 cm | 29 / 99.5 % / 97.5 % |
| house_s7003_ep000 | 28 | 99.3 % | 96.2 % | 0.2 cm | 40 / 98.6 % / 95.2 % |
| house_s7003_v2_ep000 | 31 | 99.3 % | 96.9 % | 0.2 cm | 47 / 97.0 % / 95.9 % |
| replica:room_2 (tilted) | 9 | 99.8 % | 97.6 % | 0.3 cm | 31 / 86.2 % / 97.0 % |
| replica:office_4 | 13 | 100 % | 97.2 % | 0.3 cm | 24 / 100 % / 97.4 % |

- In the two houses the camera's path crosses wall outlines 24 times, always through an opening.
- 3 to 6 % of the opening cells in the Infinigen sequences lie on a real wall, mostly along the edges.
- Relations with the new walls, 4 living-room episodes: support F1 0.912 / 0.926 / 0.943 / 0.980 (before: 0.912 / 0.926 / 0.906 / 0.980).
- 42 ms per frame in the pipeline, on the CPU.

With YOLOE masks, classifier trained without the room tested: 58 -> 51 objects (living_room_s0_ep005), 69 -> 50
(office_4); mapped wall 82 -> 89 m² and 58 -> 63 m². It also drops flat ceiling lights in office_4.

**Known limits.** Open doors become short slanted walls. Fronts of tall cabinets the detector missed can count as walls. Two
nearly coincident pieces can remain where a frame or skirting stands out. Only flat, vertical walls: curved ones, stairs and
round pillars are not modelled. Not tested with drifting poses; on real sensor depth only one 3RScan capture was run (one
wall found, nothing to score it against). The room grid (`docs/mapping.md`) does not use the surfaces yet.
