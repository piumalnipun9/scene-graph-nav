"""sgn.tracking must give, from the detection caches, the ids of the evaluated configuration
(tracking_with_siglip.yaml: SigLIP was half of the appearance then). Up to 0.1 % may differ: the
shape tests round differently since they use KD-trees (3 of 5465 ids in house_s7003_ep000, none elsewhere).

Needs the caches (SGN_CACHE) and the reference ids (SGN_REF_IDS); skipped where missing. GPU.
  python -m tests.regression.test_reproduction [all]      (all = the 8 benchmark sequences, else 2 quick ones)
"""
import os
import sys

import numpy as np

REF = os.environ.get("SGN_REF_IDS", "data/ref_ids")
QUICK = ["living_room_s0_ep005", "replica:office_4"]


def same_ids(name) -> bool | None:
    from sgn.data.base import file_name
    from eval.benchmarks.tracking import run_one
    ref = f"{REF}/{file_name(name)}__default.npy"
    if not os.path.exists(ref):
        print("skipped (no reference ids)", name)
        return None
    _, r, pred = run_one((name, "cuda", "tests/regression/tracking_with_siglip.yaml"))
    wrong = int((pred != np.load(ref)).sum())
    ok = wrong <= 0.001 * len(pred)
    print(f"{'ok  ' if ok else 'FAIL'} {name}  IDF1 {r['idf1']:.4f}  switches {r['id_switches']}  other ids {wrong}/{len(pred)}", flush=True)
    return ok


def test_living_room():
    assert same_ids(QUICK[0]) is not False


def test_replica_office():
    assert same_ids(QUICK[1]) is not False


if __name__ == "__main__":
    from eval.benchmarks.tracking import EIGHT
    res = [same_ids(n) for n in (EIGHT if sys.argv[1:] == ["all"] else QUICK)]
    sys.exit(0 if all(r is not False for r in res) else 1)
