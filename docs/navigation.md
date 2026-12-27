# Navigation (`sgn/navigation`)

A\* on the room map's 2D grid (`docs/mapping.md`), to a point or to a free spot beside a tracked object.

```bash
python -m sgn.navigation.plan outputs/run --to 12            # a track id; or words of a name: --to "black books"
```
```python
from sgn.mapping import SceneMap
from sgn.navigation import Planner
path = Planner(SceneMap.load("outputs/run/room_map.npz")).to_object(robot_xyz, tid)    # .waypoints (world), .yaw
```

- **Free space:** free cells further than the robot's radius (0.30 m) from every obstacle. Unknown cells are not entered.
  Cells near an obstacle cost more, so paths keep away from furniture where there is room.
- **Goal beside an object:** the closest reachable spots with nothing between them and the object at the object's own
  height, with room to turn (0.40 m) if there is one within 0.25 m more. The far side of a wall does not count; the table an object stands on is no hindrance. The path ends facing it.
- **An object's place** is its voxels in the map, without those seen through since.
- **Start:** the floor under the robot is often unseen, so the plan may start at the nearest free cell (at most 1 m away,
  no known obstacle in between). `unseen_start_m` is the length of that leg.
- **Refusals (`NoPath`):** the object has no cells in the map any more, or no reachable floor within 1.5 m of it.

## Check

`python -m eval.benchmarks.maps <sequences>` plans a path to every tracked object, on this map and on the voxel grid used before.
Start: Isaac Sim's spawn point (Replica), the last camera position (Infinigen). Table in `docs/mapping.md`. Summed over
the 11 runs:

| | voxel grid | this map |
|---|---|---|
| objects reached, of 714 | 695 | 712 |
| nothing in between at the end | 671 | 685 |
| smallest distance of any path to a real obstacle (m) | 0.276 | 0.285 |

Planning takes 60 to 270 ms per path (the grid: 100 to 390), with other programs running.

Walking the path with a robot: `docs/live.md`. Not there yet: replanning while the map changes, the robot's shape (a circle is used).
