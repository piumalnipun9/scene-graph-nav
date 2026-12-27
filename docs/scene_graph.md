# Scene graph (`sgn/scene_graph`)

Puts the other stages together: every object with its name, place and state, the relations that hold *now*, and a log of what
changed. `main.py` writes it when `scene_graph` is in `configs/pipeline.yaml -> stages`.

```bash
python -m sgn.scene_graph.show outputs/run                          # the whole graph as text
python -m sgn.scene_graph.show outputs/run --find "green book"      # where it is, and what happened to it
```
```python
from sgn.scene_graph import SceneGraph
g = SceneGraph.load("outputs/run/scene_graph.json")
book = g.find("green book")[0]
book.state, book.center             # present | gone; metres
g.where(book.id)                    # "on beige bookcase, on floor"
g.support(book.id); g.holds(2); g.near(2)
```

| file | |
|---|---|
| `scene_graph.json` | `nodes` (id, name, detector class, state, centre, size, first / last seen, moves), `edges` (subject, relation, object, score, by), `log` |
| `scene_graph.txt` | the same as an indented tree, with what is gone and what changed |
| `scene_graph.png` | from above, on the room map |

- **Ids** are the tracker's, also used by `room_map.npz` and `sgn.live.go_to`. Floor, ceiling and walls start at 1 000 000.
- **Places.** For each object the stage keeps where it was and when. A relation counts only if it was seen while both objects were
  where they are now: a book carried from the cabinet to the desk is no longer "on cabinet", however often it was seen
  there. What held before goes into the log (`moved`, with `from` and `to`). `relations.json` still pools all frames.
- **One support per object:** the surest of on / in / mounted_on, without circles. `near` is kept besides it.
- **Geometry fallback:** an object the relation model gives no support is put on whatever lies right under it (`"by": "geometry"`).
- **gone** means that its place was seen empty and it was not found elsewhere. It may have been taken away or moved out of sight.
- **Live use:** `SceneGraphStage.graph(...)` can be called after any frame; watching a frame costs about 1.4 ms, making the graph
  about 25 ms with 50 objects (`log=False`; 70 to 120 ms with the log of changes).

## In the background

With `configs/realtime.yaml` names and relations are made by a process beside tracking (`background.py`); the graph can be asked for at any
time and has what is there so far:

```python
graph.graph(memory, bg.relations, {t: v["name"] for t, v in bg.names.items()}, log=False)
```
A new object is a node at once, with the detector's class name until SmolDAM's comes. When an object moves, its old relations
stop counting at once; until it is scored at its new place, only the geometry fallback can place it.

Far fewer frames are scored. The same four episodes as below, ground-truth masks:

| | ep001 | ep002 | ep004 | ep005 |
|---|---|---|---|---|
| frames scored, every frame / background | 143 / 22 | 143 / 19 | 143 / 28 | 143 / 26 |
| support edges F1, every frame | 0.912 | 0.926 | 0.943 | 0.980 |
| support edges F1, background | 0.912 | 0.963 | 0.943 | 0.980 |
| without the geometry fallback, every frame | 0.816 | 0.840 | 0.902 | 0.894 |
| without the geometry fallback, background | 0.792 | 0.833 | 0.809 | 0.870 |

The model alone is a little worse with fewer frames; the fallback makes up for it. About a quarter of the names differ from those
made at the end of a run (another view: "beige cabinet" / "beige chest of drawers"); which are better was not judged. Which frames
are scored depends on timing, so runs differ slightly.

Settings: `configs/scene_graph.yaml`.

## Check

`python -m eval.benchmarks.scene_graph <runs>`: against Infinigen's graph at the end of four dynamic episodes
(living_room_s0 ep001, 002, 004, 005; every 6th frame; ground-truth masks, depth and poses).

| | ep001 | ep002 | ep004 | ep005 |
|---|---|---|---|---|
| objects still there, called present | 28 / 28 | 27 / 27 | 27 / 27 | 26 / 26 |
| objects taken away, called gone | 2 / 3 | 2 / 3 | 2 / 3 | 2 / 3 |
| present nodes in the right place (the rest are leftovers) | 29 / 32 | 27 / 29 | 27 / 28 | 26 / 28 |
| centre error, median (m) | 0.016 | 0.016 | 0.013 | 0.014 |
| support edges, F1 | **0.912** | **0.926** | **0.906** | **0.980** |
| ... without the geometry fallback | 0.816 | 0.840 | 0.863 | 0.894 |
| ... relations.json (all frames, no fallback) | 0.769 | 0.846 | 0.846 | 0.857 |
| moves logged | 2 / 6 | 1 / 4 | 2 / 5 | 0 / 3 |

The fallback was written after looking at what was missing in these episodes, so its gain may be smaller elsewhere.

**Moves are the weak spot.** No false ones are logged, but only 5 of 18 real ones are:
- 8 are pushes of 0.26-0.37 m, which the tracker does not take for a move (it needs 0.5 m);
- 5 were moved further, but the tracker gave the object a new id. If its old place is seen empty, the old node is `gone`.

Every object moved by a metre or more that kept its id is logged. Use a small `--stride`: with every 18th frame, hardly any
object was seen missing often enough to be called gone.

**With a detector's masks** (YOLOE instead of ground truth, ep005) the graph is much less clean: 58 objects, with parts of
sofas, and pieces of wall, floor and rug among them. The masks and the tracker on them are scored in
[results.md](results.md#with-a-detectors-masks); the graph itself is not.
