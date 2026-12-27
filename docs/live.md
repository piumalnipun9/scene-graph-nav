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

Not there yet: mapping from the live camera, replanning on the way (a thing put in the path is not noticed), odometry that drifts.

## Checks

`python -m tests.unit.test_live` needs no ROS. With ROS 2 but no simulator: `python3 ros2/fake_robot.py` and the bridge, then
`python -m tests.ros2.check_bridge`.
