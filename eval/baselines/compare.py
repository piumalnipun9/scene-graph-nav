"""sgn.tracking vs the original pipeline's tracking, on the same detections.

Reads the baseline's per-detection ids (eval/baselines/original_pipeline.py, <dir>/<variant>__<sequence>_pred.npz) and
ours (eval/benchmarks/tracking.py --save_ids <dir>), and scores both (and BoT-SORT alone) twice:
  all     every detection (a detection the baseline's fusion dropped counts as a track of its own)
  kept    only detections the fusion assigned to an object (its filters removed the rest): the same subset for both

  python -m eval.baselines.compare --main outputs/baseline --ours outputs/ids \
      --main_variant def <sequences...>
"""
from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np


def main():
    from sgn.data.base import file_name, open_sequence as open_episode
    from eval.baselines.original_pipeline import load_cache, score
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--main", default="outputs/baseline")
    ap.add_argument("--ours", default="outputs/ids")
    ap.add_argument("--main_variant", default="def")
    a = ap.parse_args()
    tot = {}
    for name in a.episodes:
        C = load_cache(name)
        if C.events is None:
            C.events = open_episode(name).events
        f = name.replace(":", "_").replace("+", "_")[:60]
        try:
            M = np.load(f"{a.main}/{a.main_variant}__{f}_pred.npz")
        except FileNotFoundError:
            print(name, "no baseline result"); continue
        ours = np.load(f"{a.ours}/{file_name(name)}.npy")
        keep = M["assigned"]
        sub = SimpleNamespace(obj=C.obj[keep], det_frame=C.det_frame[keep], frames=C.frames, events=C.events)
        line = [f"{name[:30]:30s} kept {keep.mean():.2f}"]
        for tag, cache, sel in [("all", C, slice(None)), ("kept", sub, keep)]:
            for who, p in [("ours", ours), ("main", M["pred"]), ("botsort", M["bot"])]:
                r = score(cache, p[sel])
                tot.setdefault((tag, who), []).append(r)
                line.append(f"{tag}/{who} {r['idf1']:.3f}/{r['id_switches']}")
        print("  ".join(line), flush=True)
    for (tag, who), rs in tot.items():
        mk = [r["moved_kept"] for r in rs if r["moved_kept"] is not None]
        print(f"{tag:5s} {who:8s} n={len(rs)} mean IDF1 {np.mean([r['idf1'] for r in rs]):.4f}  "
              f"switches {sum(r['id_switches'] for r in rs)}  moved_kept {np.mean(mk) if mk else float('nan'):.3f}")


if __name__ == "__main__":
    main()
