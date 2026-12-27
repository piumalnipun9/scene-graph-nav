# Room map (`sgn/mapping`)

What the planner works on: a thin 2D floor map (5 cm cells: free, occupied, unknown) and the things that stand on it. There
is no voxel grid of the room. Everything solid is kept once, in the form that suits it:

| | kept as | from |
|---|---|---|
| walls | flat surfaces | `sgn/structure` |
| objects | their adaptive voxels, the same ones the tracker matches with | `sgn/tracking` |
| everything else ("leftovers") | adaptive voxels, up to 512 per 1 m tile of floor | this stage |
| free floor | one bit per 2D cell | this stage |

![room_2 mapped with YOLOE masks: free white, walls and leftovers black, objects blue](img/room_map.png)

**Leftovers** are depth points 0.10 to 1.40 m above the floor that no wall and no object's voxels account for: things the detector
missed, parts of an object its voxels do not reach, and objects the tracker wrongly believes gone. So an obstacle is in the
map whether or not it was detected.

**Things that go away.** A leftover fades within 4 frames when the camera sees through its place, or when an object or wall
takes it over. An object's voxel leaves the map after it was seen through 3 times (an object was moved and the tracker kept
some voxels at the old place); the tracker's own shape is not touched. Objects the tracker holds for gone are not in the map.

**Large voxels.** A big object's voxels can be 0.4 m wide. They are drawn at most 0.10 m wide, or they would thicken walls and
close doorways; the surface they then miss becomes leftovers.

**Floor.** A cell is free when the camera measured floor there and nothing stands on it. Unknown stays unknown, except gaps of a
cell or two between free cells. One floor
level only. The map is levelled with the sequence's up direction (`room_2` is tilted by 8.7 degrees in its own frame).

**Use.** `SceneMapper.map() -> SceneMap`: `.grid` (2D), `.object_cells(track)`, `.blocked(height, track)`; saved as `room_map.npz`.

## Check

`python -m eval.benchmarks.maps <sequences>` builds this map and the 5 cm voxel grid sgn used before
(`eval/baselines/voxel_grid.py`) in one tracking pass and plans a path to every object on both. Exact depth and poses. Truth: the scan's mesh
(Replica), or the depth measured after the last change (Infinigen). Grid -> this map:

| sequence | masks | objects reached | closest path to a real obstacle (m) | memory (KB) | cells left occupied by moved objects |
|---|---|---|---|---|---|
| house_s7003_ep000 | true | 203 -> 203 of 203 | 0.38 -> 0.28 | 21,626 -> 720 | 545 -> 392 of 901 |
| living_room_s0_ep004 | true | 29 -> 29 of 29 | 0.48 -> 0.49 | 16,515 -> 388 | 54 -> 77 of 837 |
| living_room_s0_ep005 | true | 28 -> 29 of 29 | 0.31 -> 0.43 | 16,515 -> 373 | 18 -> 23 of 667 |
| replica:office_4 | true | 25 -> 25 of 25 | 0.41 -> 0.41 | 4,976 -> 241 | static |
| replica:room_2 | true | 37 -> 37 of 37 | 0.30 -> 0.39 | 3,538 -> 78 | static |
| house_s7003_ep000 | YOLOE | 139 -> 141 of 141 | 0.38 -> 0.38 | 21,626 -> 1,050 | 578 -> 513 of 857 |
| living_room_s0_ep001 | YOLOE | 54 -> 57 of 57 | 0.28 -> 0.33 | 14,942 -> 514 | 394 -> 200 of 879 |
| living_room_s0_ep004 | YOLOE | 55 -> 55 of 56 | 0.28 -> 0.33 | 14,942 -> 537 | 154 -> 131 of 825 |
| living_room_s0_ep005 | YOLOE | 51 -> 52 of 53 | 0.31 -> 0.33 | 14,942 -> 502 | 64 -> 142 of 631 |
| replica:office_4 | YOLOE | 38 -> 47 of 47 | 0.32 -> 0.32 | 4,976 -> 256 | static |
| replica:room_2 | YOLOE | 36 -> 37 of 37 | 0.39 -> 0.41 | 3,538 -> 159 | static |

- The robot's radius is 0.30 m; both maps can be off by one 5 cm cell.
- Free cells that hold a real obstacle: 0 to 0.4 % (Infinigen) and 1.5 to 2.4 % (Replica); the grid had 0 to 0.1 % and 0.1 to 0.8 %.
  Nearly all lie right beside a mapped obstacle: a wall is drawn one cell thin. On `room_2` with YOLOE 0.2 % do not, in both maps.
- 1 to 3 % of the occupied cells in Infinigen have no measured surface within 10 cm; the grid has none.
- Memory is without the objects' voxels (0.6 to 3.6 MB), which the tracker needs anyway.
- Time: 22 to 36 ms per frame on the CPU, plus the structure stage's 45 to 52 ms; the grid took 27 to 49 ms on the GPU (all taken with other jobs running).
- The wall check for YOLOE masks was trained on these rooms, among others.

**Known limits.** Not tested with noisy depth or drifting poses. What stands above 1.40 m or lies below 0.10 m is not in the
2D map. Leftovers have no identity: an undetected thing that is moved is a new obstacle.

In real time the walls and the map run in a process beside tracking (`sgn/mapping/room_process.py`; `RoomProcess.map()` gives the map at any time).

A video of the map growing, with the camera image and a planned path: `python -m scripts.map_video <seq> --cache <cache.npz> --to <track> --out map.mp4`
(options in `scripts/map_video.py`).
