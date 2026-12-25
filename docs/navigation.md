# Navigation (`sgn/navigation`)

A\* on the room map's 2D grid (`docs/mapping.md`), to a point or to a free spot beside a tracked object.

```bash
python -m sgn.navigation.plan outputs/run --to 12            # a track id; or words of a name: --to "black books"
```
```python
from sgn.mapping import RoomMap
from sgn.navigation import Planner
path = Planner(RoomMap.load("outputs/run/room_grid.npz")).to_object(robot_xyz, tid)    # .waypoints (world), .yaw
```

- **Free space:** free cells further than the robot's radius (0.30 m) from every obstacle. Unknown cells are not entered.
  Cells near an obstacle cost more, so paths keep away from furniture where there is room.
- **Goal beside an object:** the closest reachable spots with nothing between them and the object at the object's own
  height, with room to turn (0.40 m) if there is one within 0.25 m more. The far side of a wall does not count; the table an object stands on is no hindrance. The path ends facing it.
- **An object's place** is its main pieces in the map; specks its masks left on other things (connected pieces under a fifth of
  the largest) are ignored.
- **Start:** the floor under the robot is often unseen, so the plan may start at the nearest free cell (at most 1 m away,
  no known obstacle in between). `unseen_start_m` is the length of that leg.
- **Refusals (`NoPath`):** the object has no cells in the map any more, or no reachable floor within 1.5 m of it.

## Check

`python -m eval.benchmarks.navigation <sequences>`, on maps from `eval.benchmarks.mapping` (ground-truth masks, exact
poses); one path to every track. Start: Isaac Sim's spawn point (Replica), the last camera position (Infinigen).

| | room_2 | office_4 | living_room_s0_ep005 |
|---|---|---|---|
| tracks reached | 39 / 40 | 26 / 27 | 30 / 32 |
| nothing in between at the end | 39 | 25 | 30 |
| distance left to the object, median / max (m) | 0.57 / 1.48 | 0.54 / 1.42 | 0.55 / 1.39 |
| smallest distance of any path to the scan's surface (m) | 0.297 | 0.411 | no mesh |
| planning time, median / max (ms) | 76 / 405 | 102 / 228 | 222 / 447 |

The four tracks not reached: two were seen in one frame only, two are objects whose last known place is empty now.

Planning times were taken while other programs used the machine.

Walking the path with a robot: `docs/live.md`. Not there yet: replanning while the map changes, the robot's shape (a circle is used).
