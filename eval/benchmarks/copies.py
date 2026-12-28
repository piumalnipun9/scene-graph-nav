"""Objects that got more than one node: second copies or pieces, and which merge checks keep them apart.

  python -m eval.benchmarks.detector cache recorded:<dir>@room_2 --stride 1 --out <dir>
  python -m eval.benchmarks.copies <dir>/*.npz [--show 40]

Every node (confirmed, not dormant at the end) belongs to the real object that most of its masks show. Of an object's nodes
the one with the most of its surface is the main one. Another one is
  copy     at least half of its voxels lie on the main one: the same surface twice
  piece    elsewhere on the object
For both: the checks of tracking/merging.py (same_place_merge) that fail at the end, all of them; `apart`: frames in which the
two masks did not touch, of those in which both were seen. overlaps: pairs of nodes of different objects, boxes IoU > 0.3.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOM = {"wall", "floor", "ceiling", "undefined", "other", "", "beam", "pillar"}


def checks(mem, a, b, cfg, sig_weight) -> dict:
    """{check: (value, limit, passed)} for a pair of nodes."""
    from sgn.tracking.geometry import shape
    from sgn.tracking.merging import _log_size_diff, node_appearance
    size = max(np.linalg.norm(a.extent), np.linalg.norm(b.extent))
    v = {"distance": (np.linalg.norm(a.centroid - b.centroid), max(cfg.same_place_dist_m, cfg.same_place_dist_rel * size)),
         "size": (_log_size_diff(a, b), cfg.same_place_size),
         "shape": (max(shape.fit(a.V, b.V, b.sp), shape.fit(b.V, a.V, a.sp)), cfg.same_place_fit)}
    out = {k: (round(float(x), 2), round(float(m), 2), bool(x <= m)) for k, (x, m) in v.items()}
    x = float(node_appearance(a, b, sig_weight))
    out["looks"] = (round(x, 2), cfg.same_place_app, x >= cfg.same_place_app)
    out["seen apart"] = (int(frozenset((a.tid, b.tid)) in mem.distinct), 0, frozenset((a.tid, b.tid)) not in mem.distinct)
    return out


def on(a, b) -> float:
    """Share of a's voxels that lie on b."""
    return float((cKDTree(b.V).query(a.V)[0] <= max(0.03, 1.5 * a.sp, 1.5 * b.sp)).mean())


def iou(a, b) -> float:
    (a0, a1), (b0, b1) = [(n.V.min(0), n.V.max(0)) for n in (a, b)]
    vol = lambda lo, hi: float(np.prod(np.maximum(hi - lo, 0.02)))
    lo, hi = np.maximum(a0, b0), np.minimum(a1, b1)
    if (hi <= lo).any():
        return 0.0
    v = vol(lo, hi)
    return v / (vol(a0, a1) + vol(b0, b1) - v)


def run(path: str, config: str, device: str, show: int) -> dict:
    from sgn.data.cache import CachedSequence
    from sgn.tracking import load_config, merging, track_sequence, tracker
    seq, z = CachedSequence(path), np.load(path.replace(".npz", ".gt.npz"))
    cfg = load_config(config, device=device)
    both, apart = Counter(), Counter()              # by pair of track ids as they were then
    first = merging.note_distinct

    def note(mem, fi, shape_hw):
        old, mem.distinct = mem.distinct, set()
        first(mem, fi, shape_hw)
        now = [n.tid for n in mem.nodes if n.last_seen == fi]
        both.update(frozenset(p) for p in combinations(now, 2))
        apart.update(mem.distinct)
        mem.distinct |= old
    tracker.note_distinct = note
    try:
        pred, trk = track_sequence(iter(seq), cfg, len(seq.gt_id))
    finally:
        tracker.note_distinct = first
    mem = trk.mem

    def total(c, a, b):
        return sum(v for p, v in c.items() if {mem.resolve(t) for t in p} == {a, b})
    nodes, thing = {n.tid: n for n in mem.nodes if n.state == 1 and n.hits >= 2}, {}
    for t in nodes:
        r = pred == t
        g, k = Counter(zip(z["gt"][r].tolist(), z["gt_class"][r].tolist())).most_common(1)[0][0]
        thing[t] = (g, k, round(float((z["gt"][r] == g).mean()), 2))
    of = defaultdict(list)
    for t, (g, k, _) in thing.items():
        if k not in ROOM:
            of[g].append(t)
    rows, fails, sole = [], {"copy": Counter(), "piece": Counter()}, {"copy": Counter(), "piece": Counter()}
    for g, ts in of.items():
        main = max(ts, key=lambda t: sum(on(nodes[o], nodes[t]) for o in ts))
        for t in ts:
            if t == main:
                continue
            a, b = sorted((nodes[main], nodes[t]), key=lambda n: n.born)
            share = on(nodes[t], nodes[main])
            what, c = "copy" if share >= 0.5 else "piece", checks(mem, a, b, cfg.merge, cfg.score.sig_weight)
            bad = [k for k, v in c.items() if not v[2]]
            fails[what].update(bad or ["none"])
            if len(bad) == 1:
                sole[what][bad[0]] += 1
            rows.append((what, thing[t][1], g, main, t, nodes[main].hits, nodes[t].hits, round(share, 2), {k: c[k][0] for k in c}, bad,
                         f"{total(apart, main, t)}/{total(both, main, t)}"))
    other = [(a, b) for a, b in combinations(nodes, 2) if thing[a][0] != thing[b][0] and iou(nodes[a], nodes[b]) > 0.3]
    for r in sorted(rows, key=lambda r: (r[0], r[2]))[:show]:
        print("  ", *r)
    kinds = Counter(r[0] for r in rows)
    return {"sequence": Path(path).stem, "frames": len(seq), "nodes": len(nodes), "real_objects": len(of), "copies": kinds["copy"],
            "pieces": kinds["piece"], "room_or_nothing": sum(k in ROOM for _, k, _ in thing.values()),
            "merges": sum(e == "merged" for _, _, e in mem.events), "failing": {k: dict(v) for k, v in fails.items()},
            "the_only_one": {k: dict(v) for k, v in sole.items()}, "overlaps_of_different_objects": len(other),
            "of_them_all_checks_passed": sum(all(v[2] for v in checks(mem, *sorted((nodes[a], nodes[b]), key=lambda n: n.born), cfg.merge, cfg.score.sig_weight).values()) for a, b in other)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("caches", nargs="+")
    ap.add_argument("--config", default="configs/tracking.yaml")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    for p in a.caches:
        if not p.endswith(".gt.npz"):
            print(json.dumps(run(p, a.config, a.device, a.show)), flush=True)


if __name__ == "__main__":
    main()
