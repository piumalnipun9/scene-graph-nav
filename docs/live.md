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
- **Matching** without a language model is by words, in an object's name, the detector's class, or a name it had before: "sofa" does
  not find a "couch", and `sgn/live/commands.py` knows fixed sentences only.
- **A camera picture of one flat colour** stops the run with a message: Isaac Sim starts like that now and then, also with the colour
  patch. Start the simulator again.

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

Not there yet: searching at height (it stops when all the floor is known, not when every shelf was looked at),
odometry that drifts, depth noise, a simulator or robot in real time.

## Free language: the scene graph and tools for a language model

```bash
bash scripts/llm.sh start 2 && bash scripts/llm.sh pull qwen3:8b            # a server of our own (Ollama) on GPU 2; about 7 GB
python -m sgn.live.run --out outputs/live --llm qwen3:8b                    # then type
python -m sgn.live.run --out outputs/live --llm qwen3:8b --do "find a lamp" --do "+10 what have you seen so far?"   # 10 s later
```

`sgn/live/agent.py`. With every message the model gets the graph as it is now, one line per object, nearest first:

```
id | name | detector's guess | where it is | distance from the robot | size | near
12 | white ceiling light | lamp | mounted on ceiling | 2.1 m | 0.6x0.4x0.1 m | 14, 20
```

| tool | does |
|---|---|
| `go_to(object_id, name)` | walk to an object of the graph |
| `search(what, not_ids)` | explore until such an object turns up, then walk to it |
| `explore()`, `go_to_start()`, `stop()` | |

- **It says where, never how.** Paths and speeds stay with the pilot. A call is refused, and the model asked again, if the id is not in
  the graph, or the name does not belong to it.
- **The answer has a fixed form** that the server enforces (kind, thought, calls, say). With ordinary tool calling, models of this size
  said that they would go and did not, or walked off when only asked something.
- **Several steps** ("the sofa, then come back") are done in turn; one that fails does not hold up the rest. After an "if" or "or else"
  only the first step is taken, and the model decides again when it has ended.
- **While searching** the model is asked once which names the thing may have (lamp: ceiling light, lampshade, ...). New objects are
  compared with those by words, so walking does not wait for it. Asking it about each object did not work: it said yes to nearly all.
- **Questions** are answered without stopping the robot. **"stop"** acts at once, before the model is asked.
- Nothing leaves the machine. Without the server the fixed sentences still work.

`python -m eval.benchmarks.commands --model qwen3:8b`: saved graphs, no robot. The cases are ours and few; `held` cases were not used
to write the prompt, but two faults they showed (counting without end, a name with another object's id) were then fixed in the program:

| | commands, tune | commands, held | objects in a search, held | after a step |
|---|---|---|---|---|
| qwen3:8b | 25 of 28 | 30 of 33 | 17 of 21 | 6 of 8 |

With an early prompt qwen3.5:9b was as good on the tune cases and took twice as long; qwen3.5:4b was worse. It is weakest where the
list says two things at once: "the sofa next to the plant", a colour that a name does not quite have.

In `room_2` in Isaac Sim, two conversations of five and six commands, each starting without a map, with another user's job on the same GPU:

- Right: `find a lamp` (went to a ceiling light), `what have you seen so far?` on the way, `go to the sofa and then come back to where you
  started`, a change of mind on the way (`actually no, go to the sofa instead`), `is there anything I can sit on?`, `come back`.
- Wrong: `walk to the table` went to something named "dark brown bed"; `what is on the table?` was answered "a dark brown floor". The
  model can be no better than the names and relations in the graph.
- `look for a bicycle, or else go to a vase`: first it went to the vase at once; after a fix it searched, but the time limit of 300 s
  came before the search had ended, so the second half was seen only in the test without a robot.
- An answer took 1 to 7 s, median about 5 (1 to 2 without tracking on the same GPU). Tracking: 5.6 camera frames per s, 0.41 s behind
  (0.24 s in the runs above). No fall, largest tilt 23 degrees.
- One earlier run stood still for minutes, its legs against furniture while it looked round. It now gives up a blocked turn after 5 s and turns
  the other way; tested in the made-up flat only.

## Video of a run

```bash
python -m sgn.live.run --record data/robot/run1 --out outputs/live/run1 --do "find the sofa"
python -m scripts.robot_video data/robot/run1 --live outputs/live/run1 --out run1.mp4
```

Four screens: the camera with the objects found, the scene graph, the voxel map from above, the voxel map at an angle. The recorded
frames go through the pipeline again, so names and relations may come a little earlier or later than they did live.

## Checks

`python -m tests.unit.test_live` and `test_pilot` (exploring, planning again, stopping, in a made-up flat) need no ROS. With ROS 2 but no simulator: `python3 ros2/fake_robot.py` and the bridge, then
`python -m tests.ros2.check_bridge`.
