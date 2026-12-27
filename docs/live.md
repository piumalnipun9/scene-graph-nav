# Live robot (`sgn/live`, `ros2/`)

Camera images, depth and position from a ROS 2 robot, and speed commands back, over one TCP connection. sgn itself needs no
ROS: `ros2/sgn_bridge.py` runs where ROS runs (the robot, or the simulator's container) with ROS's own Python.

```
robot / Isaac Sim  <- ROS 2 topics ->  ros2/sgn_bridge.py  <- TCP 5601 ->  sgn.live.Robot
```

```bash
source /opt/ros/humble/setup.bash && python3 ros2/sgn_bridge.py          # on the ROS side; topics are options
python -m sgn.live.go_to outputs/run --to "red mug" --frame frame.json    # walk to an object of a finished run's map
python -m sgn.live.go_to outputs/run --to 12 --replica room_2 --dry_run   # only plan
```
```python
from sgn.live import Robot
with Robot("127.0.0.1:5601") as r:
    f = r.frame()                   # .rgb, .depth (m), .K, .c2w (pose at the time of the image)
    r.drive(0.3, 0.0)               # forward m/s, turn rad/s; repeat it, or the robot stops after 0.5 s
```

- **Safety:** the bridge limits speeds (0.8 m/s, 1.0 rad/s) and stops the robot when no command came for 0.5 s. Whoever reaches
  the port can drive the robot, so it listens on its own machine only unless told otherwise.
- **Images** are received reliably. With best effort one lost packet loses the image, and in Isaac Sim most depth images were
  lost. `--best_effort` is for cameras that offer nothing else.
- **Following the path** (`sgn/navigation/follow.py`): the robot heads for a point 0.35 m further along, steps sideways back to the
  line, and holds its place while it turns. Turns are slow (0.5 rad/s) and all speeds ramp up: the Go2 rolls when the turn
  rate jumps, and fell once before this.
- `go_to` writes `go_to.png` (plan red, walk green) and `go_to.json` (distance off the path, closest obstacle, tilt).

## Isaac Sim

`scripts/sim.sh start room_2 2` starts a Go2 in a Replica scan on GPU 2, in its own container and network, with the bridge on
port 5601. It needs a checkout of isaac-go2-ros2 in `data/sim/code` and about 6.5 GB of GPU memory.

Measured in `room_2` with a map made beforehand (ground-truth masks and poses), and the simulator's exact odometry:

- 8 frames per second of wall time at 1280 x 720; the simulator runs at about a quarter of real time.
- 96 % of a frame's depth points fall on a mapped surface or the cell next to it.
- Ten walks in a row, 46 m in all, to objects on every side of the room:

| | |
|---|---|
| arrived / fell | 10 / 0 |
| furthest off the path, median / worst (m) | 0.13 / 0.23 |
| distance from the planned end, worst (m) | 0.15 |
| closest to a mapped obstacle, robot's centre, worst (m) | 0.25 |
| largest tilt, median / worst (degrees) | 16 / 31 |

A tilt of 31 degrees is a stumble: ten walks do not show that the robot never falls.

These ten walks used the voxel grid sgn had before. On the present map (`docs/mapping.md`, YOLOE masks, before its last two small
changes) six more walks, 15 m in all, arrived without a fall: at most 0.29 m off the path, 0.35 m from a mapped obstacle, tilt 27 degrees.

**Colours.** `scripts/sim_replica_colours.patch` has to be applied to the simulator's code once (`patch -p1` in `data/sim/code`).
Without it a Replica room is one flat grey in the camera image: depth, walls and paths are right, but no object is recognised.

## Without a map: commands while the graph is built

```bash
CUDA_VISIBLE_DEVICES=2,0 python -m sgn.live.run --background_device cuda:1 --out outputs/live       # type commands
python -m sgn.live.run --out outputs/live --do "find the vase" --do "what is on the table"           # or give them here
```

The robot starts knowing nothing. `find ...` / `go to ...` sends it to the object if it has been seen, else it explores until it
has; a new command replaces the old one at any time. Questions (`where is ...`, `what is on ...`, `what do you see`) are answered from
the graph as it is. In Python: `sgn.live.session.Session` (`do(text)`, `status`, `graph()`).

- **Processes:** perception, walls + map, names + relations, and the pilot; tracking is a thread of the main one. Maps go straight to
  the pilot twice a second, so driving never waits for tracking.
- **Pilot** (`sgn/live/pilot.py`): one thread sends speeds 20 times a second, one plans. Every new map is checked: something new on the
  path, a goal that moved, or an edge that has been seen meanwhile give a new plan. Without a new map for 3 s the robot stands still.
- **Exploring** (`sgn/navigation/explore.py`): to the edges of the known floor that can be reached, long and near ones first.
- **The floor at its feet** is not visible to the camera. Within 1.2 m of the first place it counts as free on the sides the robot has
  looked to, unless something was seen there. A low thing right beside the robot at the start would be missed.
- **Matching** is by words, in an object's name, the detector's class, or a name it had before. "sofa" does not find a "couch".
  `sgn/live/commands.py` knows fixed sentences only; a language model can take its place.

Tried in `room_2` in Isaac Sim, tracking on one GPU, the simulator and names + relations on another one that also ran a second
simulator. Three runs, each starting without a map; exact depth and poses:

| run | camera frames per s | delay, median (ms) | floor known | free cells with an unmapped obstacle | real objects found | objects in the graph | walked (m) | largest tilt |
|---|---|---|---|---|---|---|---|---|
| explore (grey images, before the colour patch) | 6.3 | 166 | 97 % | 0.3 % | - | - | 6.5 | 19 |
| commands, first try | 5.9 | 252 | 100 % | 0.4 % | 16 of 30 | 68 | 5.3 | 46 |
| commands, after fixes | 5.9 | 237 | 88 % | 0.2 % | 11 of 30 | 58 | 5.2 | 26 |
| for comparison: the dataset's recording | | | 90 % | 0.2 % | 22 of 30 | 36 | | |

- `find the vase`: on its way 0.5 s after the command, there after 38 s (the simulator ran at about 1/6 of real time).
- The bicycle that is not there: explored, then "not found". `go to the lamp` failed: the lamps are called "ceiling light".
- The graph from the robot's camera is worse than from the recording: fewer real objects, more doubles and pieces of wall.
- No fall. The tilt of 46 degrees was a stumble at the edge of the rug, 0.5 m from anything else.
- `python -m eval.benchmarks.live room_2 <run>` makes these numbers.

Not there yet: free language, searching at height (it stops when all the floor is known, not when every shelf was looked at),
odometry that drifts, depth noise, a simulator or robot in real time.

## Checks

`python -m tests.unit.test_live` and `test_pilot` (exploring, planning again, stopping, in a made-up flat) need no ROS. With ROS 2 but no simulator: `python3 ros2/fake_robot.py` and the bridge, then
`python -m tests.ros2.check_bridge`.
