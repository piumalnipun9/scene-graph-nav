"""A run's scene graph against the ground-truth graph of a dynamic Infinigen episode, at the end of the run.

  python -m eval.benchmarks.scene_graph outputs/run [outputs/run2 ...]        # runs of main.py with ground-truth masks

A track is the object most of its detections belong to; only objects the camera saw count. An object with several
tracks is judged by the one seen last. Objects moved away and not seen since cannot be known to be elsewhere: left out.
  present / gone    objects still there that the graph calls present; objects taken away that it calls gone
  right_place       of all nodes called present: within 0.5 m of where their object is now (the rest are leftovers)
  center_m          distance of a present node's centre to the object's
  support           "on" edges (on / in in ours: Infinigen calls books in a bookcase "on") between seen objects or the floor
  all_frames        the same for relations.json, where every frame counts, before and after a move alike
  model_only        the same without the edges found by geometry
  moves             objects moved (> 0.15 m) and seen before and after: logged as moved; with the right new support;
                    false: logged moves of objects that did not move;
                    same_track: how many of them the tracker gave the same id before and after
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from sgn.data.base import open_sequence
from sgn.scene_graph import SceneGraph

FLOOR = 1_000_000


def f1(pred: set, gt: set) -> dict:
    tp = len(pred & gt)
    return {"tp": tp, "found": len(pred), "true": len(gt), "f1": round(2 * tp / max(len(pred) + len(gt), 1), 3)}


def check(run: Path) -> dict:
    summary = json.load(open(run / "summary.json"))
    seq = open_sequence(summary["sequence"])
    g, z = SceneGraph.load(run / "scene_graph.json"), np.load(run / "tracks.npz")
    votes, seen = defaultdict(Counter), defaultdict(list)
    for t, o, f in zip(z["track_id"], z["gt_id"], z["frame"]):
        votes[int(t)][int(o)] += 1
        seen[int(o)].append(int(f))
    obj = {t: c.most_common(1)[0][0] for t, c in votes.items()}
    last = int(z["frame"].max())
    truth = seq.graph(seq.state_index(last))
    node = {n["id"]: n for n in truth["nodes"]}
    floors = {i for i, n in node.items() if n["class"] == "floor"}
    as_id = lambda i: FLOOR if i in floors or i == FLOOR else i

    track = {}                                      # object -> its node (the one seen last)
    for t, n in g.nodes.items():
        if n.kind == "object" and (obj[t] not in track or n.last_seen > g.nodes[track[obj[t]]].last_seen):
            track[obj[t]] = t
    here = [o for o in track if o in node]
    away = [o for o in track if o not in node]
    moved, first_center = {}, {}
    for e in seq.events:                            # the frame an object moved last, and whether it was seen since
        if e["type"] in ("move", "carry") and e["frame"] <= last:
            for o in map(int, e["objects"]):
                moved[o] = e["frame"]
                before = {n["id"]: n for n in seq.graph(0)["nodes"]}
                first_center[o] = before[o]["centroid"] if o in before else None
    # an object moved away and not seen since cannot be known to be elsewhere
    stale = {o for o, f in moved.items() if o in track and max(seen[o]) < f}
    dist = {o: float(np.linalg.norm(np.array(g.nodes[track[o]].center) - node[o]["centroid"])) for o in here if o not in stale}

    # support edges
    countable = {o for o in here if o not in stale}
    gt = {(e["subject"], as_id(e["object"])) for e in truth["edges"]
          if e["relation"] == "on" and e["subject"] in countable and (as_id(e["object"]) == FLOOR or e["object"] in countable)}
    known = {s for s, _ in gt}
    name = lambda t: FLOOR if t == FLOOR else obj.get(t, -t)
    up = [e for e in g.edges if e.relation in ("on", "in")]
    ours, model = ({(name(e.subject), name(e.object)) for e in up if e.by in by} for by in (("model", "geometry"), ("model",)))
    every = {(name(e["subject"]), name(e["object"])) for e in json.load(open(run / "relations.json"))["edges"]
             if e["relation"] in ("on", "in")} if (run / "relations.json").exists() else set()
    only = lambda s: {(a, b) for a, b in s if a in known}

    # moves
    far = [o for o in moved if o in track and o in node and o not in stale and min(seen[o]) < moved[o] and first_center[o]
           and np.linalg.norm(np.array(first_center[o]) - node[o]["centroid"]) > 0.15]
    logged = {obj[x["id"]] for x in g.log if x["event"] == "moved"}
    kept = sum(bool({t for t, f in zip(z["track_id"][z["gt_id"] == o], z["frame"][z["gt_id"] == o]) if f < moved[o]}
                    & {t for t, f in zip(z["track_id"][z["gt_id"] == o], z["frame"][z["gt_id"] == o]) if f >= moved[o]}) for o in far)
    there = [t for t, n in g.nodes.items() if n.kind == "object" and n.state == "present" and obj[t] not in stale]
    right = sum(obj[t] in node and np.linalg.norm(np.array(g.nodes[t].center) - node[obj[t]]["centroid"]) < 0.5 for t in there)
    support_ok = sum((o, b) in ours for o, b in gt if o in far)
    return {"run": run.name, "sequence": summary["sequence"], "objects": len(track),
            "present": f"{sum(g.nodes[track[o]].state == 'present' for o in here if o not in stale)}/{len(here) - len(stale & set(here))}",
            "gone": f"{sum(g.nodes[track[o]].state == 'gone' for o in away)}/{len(away)}",
            "right_place": f"{right}/{len(there)}",
            "center_m_median": round(float(np.median(list(dist.values()))), 3), "center_m_max": round(max(dist.values()), 3),
            "support": f1(only(ours), gt), "model_only": f1(only(model), gt), "all_frames": f1(only(every), gt),
            "moves_logged": f"{sum(o in logged for o in far)}/{len(far)}",
            "moves_same_track": f"{kept}/{len(far)}", "moves_support": f"{support_ok}/{sum(o in far for o, _ in gt)}",
            "moves_false": sorted(f"{node.get(o, {}).get('class')} {o}" for o in logged - set(moved)),
            "wrong": sorted(f"{node.get(a, {}).get('class', a)} {a} on {'floor' if b == FLOOR else node.get(b, {}).get('class', b)} {b}"
                            for a, b in only(ours) - gt),
            "missed": sorted(f"{node[a]['class']} {a} on {'floor' if b == FLOOR else node[b]['class']} {b}" for a, b in gt - ours)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    for r in ap.parse_args().runs:
        print(json.dumps(check(Path(r))), flush=True)


if __name__ == "__main__":
    main()
