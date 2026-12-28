"""The tracker with a detector's masks instead of ground-truth masks.

  python -m eval.benchmarks.detector cache <sequence> --stride 6 --out <dir> [--segmentation yoloe]
  python -m eval.benchmarks.detector run <dir>/*.npz [--max_share 0.4] [--config configs/tracking.yaml]

cache  runs perception once, without the segmenter's own limit on mask size, and stores the tracker's inputs. Every
       mask is compared with the ground truth: the instance covering >= 50 % of it (`gt`, -1 if none) and what that is
       (`what`: object | structure | other). Also its share of the image before masks are made disjoint (`share`).
run    replays the tracker and reports
  idf1          identity F1 over the masks that show an object (one mask per object and frame: the largest)
  objects       objects that got a node seen at least twice / objects the masks show at least twice
  duplicates    further nodes on an object that already has one
  background    nodes (seen at least twice) whose masks show mostly structure or no single thing
  blocked       duplicate pairs left at the end, by the first merge check (tracking/merging.py) that stops them
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml


def cache(name: str, stride: int, out: str, backend: str, as_live: bool = False, device: str = "cuda") -> None:
    from sgn.data.base import file_name, open_sequence, set_roots
    from sgn.data.cache import CacheWriter
    from sgn.perception.config import load_config
    from sgn.perception.pipeline import Perception
    from sgn.perception.segmentation import yoloe

    set_roots(**(yaml.safe_load(open("configs/pipeline.yaml")).get("paths") or {}))
    cfg = load_config("configs/perception.yaml")
    cfg.segmentation.backend = backend
    cfg.segmentation.params = dict(yaml.safe_load(open("configs/perception.yaml"))["segmentation"][backend])
    if not as_live:
        cfg.segmentation.params["max_share"] = 1.0
        cfg.features.boundary = ""
    seq = open_sequence(name)
    per, writer = Perception(cfg, seq, device), CacheWriter()
    first, sizes = yoloe.disjoint, {}

    def disjoint(masks, *a, **k):                   # remember the sizes before the masks are made disjoint
        res = first(masks, *a, **k)
        sizes["px"] = [int(m.sum()) for m, r in zip(masks, res) if r.sum() >= cfg.features.min_mask_px]
        return res
    yoloe.disjoint = disjoint
    extra = defaultdict(list)
    uid = 1_000_000
    for fi, i in enumerate(range(0, seq.n_frames, stride)):
        rec, labels = per(fi, i)
        nodes = seq.nodes(i)
        ids, ms = seq.object_masks(i, kinds={n["kind"] for n in nodes.values()}, min_px=1)
        inst = np.full((seq.H, seq.W), -1, np.int64)
        for o, m in zip(ids, ms):
            inst[m] = o
        rows, used = [None] * len(rec.detections), set()
        for k in np.argsort([-m.sum() for m in rec.masks]) if len(rows) else []:
            v, c = np.unique(inst[rec.masks[k]], return_counts=True)
            g = int(v[c.argmax()]) if c.max() >= 0.5 * rec.masks[k].sum() else -1
            kind = nodes[g]["kind"] if g >= 0 else ""
            what = {"countable": "object", "structural": "structure"}.get(kind, "other")
            own = what == "object" and g not in used
            if own:
                used.add(g)
            else:
                uid += 1
            rec.detections[k].gt_id = g if own else uid
            rows[k] = (g, what, str(nodes[g]["class"]) if g >= 0 else "", sizes["px"][rec.keep[k]] / (seq.H * seq.W))
        for r in rows:
            for key, v in zip(("gt", "what", "gt_class", "share"), r):
                extra[key].append(v)
        writer.add(i, rec.frame, rec.detections, rec.parts, labels)
    path = Path(out) / f"{file_name(name)}_{backend}_s{stride}.npz"
    writer.save(str(path), seq.K, seq.H, seq.W, cfg.features.quarter, stride, seq.events)
    np.savez(path.with_suffix(".gt"), **{k: np.array(v) for k, v in extra.items()})
    print(path, len(extra["gt"]), dict(Counter(extra["what"])), flush=True)


def why_not_merged(mem, a, b, cfg, sig_weight) -> str:
    from sgn.tracking.geometry import shape
    from sgn.tracking.merging import _log_size_diff, node_appearance
    size = max(np.linalg.norm(a.extent), np.linalg.norm(b.extent))
    if np.linalg.norm(a.centroid - b.centroid) > max(cfg.same_place_dist_m, cfg.same_place_dist_rel * size):
        return "distance"
    if _log_size_diff(a, b) > cfg.same_place_size:
        return "size"
    if max(shape.fit(a.V, b.V, b.sp), shape.fit(b.V, a.V, a.sp)) > cfg.same_place_fit:
        return "shape"
    if node_appearance(a, b, sig_weight) < cfg.same_place_app:
        return "looks"
    return "seen apart" if frozenset((a.tid, b.tid)) in mem.distinct else "none"


def run(path: str, max_share: float, config: str, drop: tuple = (), device: str = "cuda") -> dict:
    from eval.metrics.tracking import idf1
    from sgn.data.cache import CachedSequence
    from sgn.tracking import load_config, track_sequence
    seq, z = CachedSequence(path), np.load(path.replace(".npz", ".gt.npz"))
    ok = (z["share"] <= max_share) & ~np.isin(seq.cls, list(drop))
    seq.rows = [r[ok[r]] for r in seq.rows]
    cfg = load_config(config, device=device)
    pred, trk = track_sequence(iter(seq), cfg, len(ok))
    gt, what = z["gt"], z["what"]
    own = seq.gt_id < 1_000_000
    use = ok & own
    tracks = {}                                     # track -> what its masks show most often
    for t in np.unique(pred[ok]):
        r = pred == t
        if r.sum() >= 2:
            tracks[int(t)] = Counter(int(g) if w == "object" else w if g >= 0 else "mixed"
                                     for g, w in zip(gt[r], what[r])).most_common(1)[0][0]
    of = defaultdict(list)
    for t, o in tracks.items():
        if isinstance(o, int):
            of[o].append(t)
    shown = {int(o) for o, c in Counter(gt[own]).items() if c >= 2}
    nodes = {n.tid: n for n in trk.mem.nodes}
    blocked = Counter(why_not_merged(trk.mem, nodes[a], nodes[b], cfg.merge, cfg.score.sig_weight)
                      for ts in of.values() for a, b in combinations([t for t in ts if t in nodes and nodes[t].state != 2], 2))
    return {"sequence": Path(path).stem, "masks": int(ok.sum()), "dropped": int((~ok).sum()),
            "dropped_objects": int((~ok & own).sum()), "idf1": round(idf1(seq.gt_id[use], pred[use]), 4),
            "objects": f"{len(shown & set(of))}/{len(shown)}", "lost": sorted({str(z['gt_class'][gt == o][0]) for o in shown - set(of)}),
            "duplicates": sum(len(t) - 1 for t in of.values()),
            "background": sum(o in ("structure", "mixed") for o in tracks.values()),
            "nodes": len(tracks), "merges": sum(e == "merged" for _, _, e in trk.mem.events), "blocked": dict(blocked)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="do", required=True)
    c = sub.add_parser("cache")
    c.add_argument("sequence")
    c.add_argument("--stride", type=int, default=6)
    c.add_argument("--out", required=True)
    c.add_argument("--segmentation", default="yoloe")
    c.add_argument("--as_live", action="store_true", help="keep the limit on mask size and the wall check, as in the pipeline")
    r = sub.add_parser("run")
    r.add_argument("caches", nargs="+")
    r.add_argument("--max_share", type=float, default=1.0)
    r.add_argument("--drop", default="", help="also leave out masks with these labels, comma separated")
    r.add_argument("--config", default="configs/tracking.yaml")
    a = ap.parse_args()
    if a.do == "cache":
        return cache(a.sequence, a.stride, a.out, a.segmentation, a.as_live)
    for p in a.caches:
        if not p.endswith((".gt.npz",)):
            print(json.dumps(run(p, a.max_share, a.config, tuple(a.drop.split(",")) if a.drop else ())), flush=True)


if __name__ == "__main__":
    main()
