"""A run in a Replica room against the scan itself: is the map right, and are the objects there?

  python -m eval.benchmarks.live room_2 outputs/live/run          # mapped from the simulated robot's camera
  python -m eval.benchmarks.live room_2 outputs/run --recorded    # mapped from the dataset's recording, for comparison

map      wrong_free: free cells that hold a real obstacle (0.10 to 1.40 m above the floor); _alone: not beside a mapped one
         no_truth: occupied cells with nothing real within 10 cm;  seen: share of the room's real floor that is known
objects  found: real objects (furniture and things, not walls or rugs) that a present node of the graph covers: the
         node's box and the object's overlap by at least IOU (volume)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from sgn.data.base import open_sequence, set_roots
from sgn.live.go_to import apply, replica_frame
from sgn.mapping import FREE, OCCUPIED, UNKNOWN, SceneMap

IOU = 0.15


def boxes(seq, T, least=200):
    P, lab = apply(T, np.asarray(seq.tree.data)), seq.vlabel
    out = {}
    for i, n in seq.nodes(0).items():
        p = P[lab == i]
        if n["kind"] == "countable" and len(p) >= least:
            out[i] = (n["class"], np.percentile(p, 2, axis=0), np.percentile(p, 98, axis=0))
    return P, out


def cover(a, b) -> float:
    lo, hi = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
    v = lambda x: float(np.prod(np.maximum(x[1] - x[0], 0.02)))
    i = float(np.prod(np.maximum(hi - lo, 0)))
    return i / (v(a) + v(b) - i)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scene")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--recorded", action="store_true")
    a = ap.parse_args()
    set_roots(**(yaml.safe_load(open("configs/pipeline.yaml")).get("paths") or {}))
    seq = open_sequence(f"replica:{a.scene}")
    for run in map(Path, a.runs):
        room = SceneMap.load(run / "room_map.npz")
        g = room.grid
        P, real = boxes(seq, np.eye(4) if a.recorded else replica_frame(a.scene))
        L = P @ g.R.T
        h = L[:, 2] - g.floor_z
        cell = np.floor((L[:, :2] - g.origin) / g.resolution).astype(int)
        inside = ((cell >= 0) & (cell < g.state.shape)).all(1)

        def mask(m):
            out = np.zeros(g.state.shape, bool)
            out[tuple(cell[m & inside].T)] = True
            return out
        high = (h > 0.10) & (h < 1.40)
        true, free, occ = mask(high), g.state == FREE, g.state == OCCUPIED
        d = cKDTree(L[high][:, :2]).query(g.origin + (np.argwhere(occ) + 0.5) * g.resolution)[0]
        solid = set(map(tuple, np.unique(cell[high], axis=0).tolist()))
        low = np.array([c for c in np.unique(cell[np.abs(h) < 0.04], axis=0).tolist() if tuple(c) not in solid]).reshape(-1, 2)
        ok = ((low >= 0) & (low < g.state.shape)).all(1)
        r = {"run": str(run), "floor_z": round(g.floor_z, 3), "free_m2": round(float(free.sum()) * g.resolution ** 2, 1),
             "wrong_free": round(float(true[free].mean()), 4),
             "wrong_free_alone": round(float((true & ~binary_dilation(occ, np.ones((3, 3))))[free].mean()), 4),
             "no_truth": round(float((d > 0.10).mean()), 4),
             "seen": round(float((g.state[tuple(low[ok].T)] != UNKNOWN).sum() / max(len(low), 1)), 3)}
        nodes = [n for n in json.load(open(run / "scene_graph.json"))["nodes"] if n["kind"] == "object" and n["state"] == "present"]
        nb = {n["id"]: (np.array(n["center"]) - np.array(n["size"]) / 2, np.array(n["center"]) + np.array(n["size"]) / 2) for n in nodes}
        name = {n["id"]: n["name"] for n in nodes}
        got, used = [], set()
        for i, (cls, lo, hi) in real.items():
            best = max(nb, key=lambda t: cover(nb[t], (lo, hi)), default=None)
            v = 0 if best is None else cover(nb[best], (lo, hi))
            if v >= IOU:
                used.add(best)
            got.append((cls, round(v, 2), name[best] if v >= IOU else None))
        r.update(objects=len(real), found=sum(x[2] is not None for x in got), nodes=len(nodes), nodes_matched=len(used))
        print(json.dumps(r), flush=True)
        print("   " + "; ".join(f"{c} -> {n or '-'}" for c, v, n in sorted(got, key=lambda x: (x[2] is None, x[0]))), flush=True)


if __name__ == "__main__":
    main()
