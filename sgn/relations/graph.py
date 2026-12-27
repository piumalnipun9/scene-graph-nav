"""Per-frame pair scores -> scene-graph edges.

A pair's score for a relation is the best phrase of its group (sgn.relations.vocab.GROUPS) in a frame, averaged over the
frames that scored the pair. Then, with one threshold per relation (chosen on 3RScan validation scans,
RelateAnything3D's ra3d.eval.thresholds):
  near                   symmetric: max of both directions, kept once (s < o)
  on, mounted_on         one parent per subject: its best object, if above the threshold
  in                     every pair above the threshold
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .vocab import GROUPS

RELS = list(GROUPS)
UNIQUE_PARENT = {"on", "mounted_on"}


def pooled(sub, obj, scores, vocab) -> dict:
    """{(s, o): {relation: mean over the frames the pair was scored of its group's best phrase}}."""
    vocab = [str(v) for v in vocab]
    cols = {r: [i for i, v in enumerate(vocab) if v in g] for r, g in GROUPS.items()}
    sc = np.asarray(scores, np.float32).reshape(len(sub), -1)
    best = np.stack([sc[:, c].max(1) if c else np.zeros(len(sc)) for c in cols.values()], 1)
    pairs = np.stack([np.asarray(sub, np.int64), np.asarray(obj, np.int64)], 1)
    k = pairs[:, 0] != pairs[:, 1]
    pairs, best = pairs[k], best[k]
    if not len(pairs):
        return {}
    _, first, inv = np.unique(pairs[:, 0] << 32 | pairs[:, 1], return_index=True, return_inverse=True)
    acc = np.zeros((len(first), len(RELS)))
    np.add.at(acc, inv, best)
    mean = (acc / np.bincount(inv)[:, None]).tolist()
    order = np.argsort(first)                               # as the pairs came: ties go to the earlier one
    return {(s, o): dict(zip(RELS, mean[i])) for i, (s, o) in zip(order.tolist(), pairs[first[order]].tolist())}


def _undirected(pool: dict, rel: str) -> dict:
    best = defaultdict(float)
    for (s, o), v in pool.items():
        k = (min(s, o), max(s, o))
        best[k] = max(best[k], v[rel])
    return best


def edges(pool: dict, thr: dict) -> set:
    """{(s, relation, o)} from pooled scores and per-relation thresholds."""
    out = set()
    for rel in RELS:
        if rel not in thr:
            continue
        if rel == "near":
            out |= {(s, rel, o) for (s, o), v in _undirected(pool, rel).items() if v >= thr[rel]}
        elif rel in UNIQUE_PARENT:
            top = {}
            for (s, o), v in pool.items():
                if v[rel] >= thr[rel] and v[rel] > top.get(s, (None, -1))[1]:
                    top[s] = (o, v[rel])
            out |= {(s, rel, o) for s, (o, _) in top.items()}
        else:
            out |= {(s, rel, o) for (s, o), v in pool.items() if v[rel] >= thr[rel]}
    return out


def ranked(pool: dict, rel: str) -> list:
    """[(score, s, o)] of every scored pair for one relation (near: undirected)."""
    if rel == "near":
        return [(v, s, o) for (s, o), v in _undirected(pool, rel).items()]
    return [(v[rel], s, o) for (s, o), v in pool.items()]
