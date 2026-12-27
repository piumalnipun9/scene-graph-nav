"""The pair scores of every frame so far, and the graph they give. No model and no torch: the scores may come from another process."""
from __future__ import annotations

import numpy as np

from .graph import edges, pooled
from .vocab import PHRASES
from ..structure import structure_name

# Edge thresholds chosen on the 3RScan validation scans (RelateAnything3D: ra3d.eval.thresholds) for the released heads.
THRESHOLDS = {
    "stage2_3d": {"on": 0.77, "in": 0.85, "mounted_on": 0.96, "near": 0.93},
    "original": {"on": 0.23, "in": 0.49, "mounted_on": 0.29, "near": 0.24},
}


class PairScores:
    def __init__(self, vocab=PHRASES, thresholds: dict | None = None, structure=None):
        """structure: a Structure, or a Surfaces of one (for joined walls)."""
        self.vocab, self.thresholds, self.structure = list(vocab), thresholds or THRESHOLDS["stage2_3d"], structure
        self.reset_records()

    def reset_records(self, keep_count: bool = False):
        self.records = {"frame": [], "sub": [], "obj": [], "scores": []}
        self.fi = self.fi if keep_count else 0

    def add(self, sub, obj, scores) -> None:
        """One frame's pairs."""
        if len(sub):
            for k, v in (("sub", sub), ("obj", obj), ("scores", scores), ("frame", np.full(len(sub), self.fi))):
                self.records[k].append(v)
        self.fi += 1

    def pooled(self, resolve=None, keep=None) -> dict:
        """{(s, o): {relation: score}} over every frame so far. resolve: id -> current id (a tracker's merges);
        keep(frames, subjects, objects) -> bool array: which of the scored pairs to use."""
        r = self.records
        if not r["sub"]:
            return {}
        sub, obj = np.concatenate(r["sub"]), np.concatenate(r["obj"])
        wall = self.structure.resolve if self.structure is not None else int

        def fix(ids):
            u, inv = np.unique(ids, return_inverse=True)
            return np.array([wall(i) if structure_name(i) else resolve(i) if resolve else i for i in u.tolist()], np.int64)[inv]
        sub, obj = fix(sub), fix(obj)
        sc = np.concatenate(r["scores"])
        if keep is not None:
            k = keep(np.concatenate(r["frame"]), sub, obj)
            sub, obj, sc = sub[k], obj[k], sc[k]
        return pooled(sub, obj, sc, self.vocab) if len(sub) else {}

    def graph(self, thresholds: dict | None = None, structure_subjects: bool = False, resolve=None, keep=None) -> set:
        """{(subject id, relation, object id)} over every frame so far (relations: on, in, near, mounted_on).
        Floor / ceiling / wall are objects of relations only, unless structure_subjects. resolve, keep: as pooled()."""
        return self.graph_of(self.pooled(resolve, keep), thresholds, structure_subjects)

    def graph_of(self, pool: dict, thresholds: dict | None = None, structure_subjects: bool = False) -> set:
        """graph(), from scores that pooled() gave."""
        e = edges(pool, thresholds or self.thresholds)
        return e if structure_subjects else {x for x in e if structure_name(x[0]) is None}

    @staticmethod
    def name(i: int, labels: dict | None = None) -> str:
        """Display name: floor / ceiling / wall for structure ids, labels[i] or the id otherwise."""
        return structure_name(i) or (labels or {}).get(i, str(i))
