# Room map (`sgn/mapping`)

One dense 5 cm voxel grid of everything the camera saw, and its 2D version for a planner. Objects keep their own
adaptive voxels (`sgn/tracking/geometry/voxels.py`) for matching and relations; the two are linked by track id.

**Per frame.** Cells with a depth point in them gain score (occupied). Cells in front of the measured surface lose score
(free). All other cells stay unknown. The grid uses depth alone, so an obstacle is in it whether or not it was detected.
Each occupied cell also stores the track id of the object whose mask most of its points fell in.

**Moved objects.** When the tracker restarts an object's shape at a new place, or merges a new track into an old one, the
object's old cells become unknown at once. Otherwise they are cleared when the camera next sees through them.

**Levelling.** The grid is turned so that the sequence's up direction (`up`, default +z) is vertical. Replica's `room_2`
is tilted by 8.7 degrees in its own frame.

**2D map** (`RoomGrid.flatten() -> Grid2D`). Obstacle: any occupied cell from 0.10 to 1.40 m above the floor. Free: no
obstacle, and the floor or the space just above it was seen. Unknown is kept as unknown. One floor level only.

**Memory.** 3 bytes per cell for the grid's bounding box: 3.5 to 16.5 MB on the sequences below.

## Check

`python -m eval.benchmarks.mapping <sequences>`: tracks from cached ground-truth-mask detections, exact depth and poses.

| static scans, against the mesh | room_2 | office_4 |
|---|---|---|
| visible mesh cells marked occupied | 99.5 % | 99.5 % |
| occupied cells with the mesh in or next to them | 100 % | 100 % |
| 2D cells called free that hold an obstacle (all of them next to a mapped obstacle) | 0.1 % | 0.9 % |

| rooms with changes | living_room_s0_ep004 | living_room_s0_ep005 |
|---|---|---|
| cells that moved / removed objects left empty | 727 | 625 |
| still occupied at the end | 54 | 18 |
| the same without clearing by track id | 57 | 18 |

Seeing through the old place does nearly all of the work; clearing by track id matters only where the camera does not
look again. `footprint` was chosen on these four sequences (1.0 left 155 and 78 cells without clearing by id). Not tested with
noisy depth or drifting poses. About 20 ms per frame on a shared 16 GB GPU.
