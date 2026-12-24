"""Check the room grid. Tracks come from the cached detections (data/cache), depth from the sequence.

  python -m eval.benchmarks.mapping replica:room_2 replica:office_4 living_room_s0_ep005 [--out dir]

Replica: against the scan's mesh. near_mesh: occupied cells with a mesh vertex in them or next to them; found: mesh
cells the camera saw (not unknown) that are occupied; false_free_2d: cells the 2D map calls free that hold a mesh
obstacle. Episodes with changes: ghost = cells an object left (moved / removed, nothing measured there afterwards) that
are still occupied at the end, with and without clearing by track id.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from sgn.data.base import open_sequence
from sgn.data.cache import CachedSequence, find
from sgn.mapping import FREE, MappingConfig, MappingStage
from sgn.mapping.config import load_config
from sgn.tracking import load_config as load_tracking, track_sequence

CACHE_DIR = os.environ.get("SGN_CACHE", "data/cache")


def run(name: str, cfg: MappingConfig):
    """One tracking pass, two maps: with and without clearing moved objects' cells. depth: kept for ghosts()."""
    seq, cache = open_sequence(name), CachedSequence(find(CACHE_DIR, name))
    st, plain = (MappingStage(cfg, getattr(seq, "up", (0, 0, 1))) for _ in range(2))
    plain.grid.forget_object = lambda *a: 0
    now, depth = {}, {}

    def frames():
        for frame, dets, rows in cache:
            now.update(frame=frame, dets=dets)
            yield frame, dets, rows

    def after(ids, trk):
        f, st.mem = now["frame"], trk.mem
        h, w = f.shape
        masks = np.stack([np.unpackbits(d.mask_q)[:h * w].reshape(h, w) for d in now["dets"]]).astype(bool) if ids else None
        i = int(cache.frames[f.index])
        d = seq.depth(i)
        st.step(d, f.K, f.c2w, masks, ids, trk.mem)
        if seq.events:
            depth[i] = d
            plain.step(d, f.K, f.c2w, masks, ids, trk.mem)
    track_sequence(frames(), load_tracking("configs/tracking.yaml", device=cfg.device), len(cache.gt_id), after_step=after)
    return seq, st, plain, depth


def cells_of(P: np.ndarray, g) -> np.ndarray:
    """World points -> a mask of the grid's cells that hold one."""
    i = np.floor(P @ g.R.T / g.s).astype(int) - g.lo
    i = i[((i >= 0) & (i < g.shape)).all(1)]
    m = np.zeros(tuple(g.shape), bool)
    m[tuple(i.T)] = True
    return m


def against_mesh(seq, st) -> dict:
    from scipy.ndimage import binary_dilation
    g = st.grid
    sc, mesh = g.score.cpu().numpy(), cells_of(np.asarray(seq.tree.data), g)
    occ, near = sc > 0, binary_dilation(mesh, np.ones((3, 3, 3)))
    f = g.flatten()
    h = (np.arange(g.shape[2]) + g.lo[2] + 0.5) * g.s - f.floor_z
    obstacle = mesh[:, :, (h > g.cfg.min_height_m - 0.01) & (h < g.cfg.max_height_m)].any(2)
    deep = obstacle & ~binary_dilation(f.state == 1, np.ones((3, 3)))
    return {"near_mesh": round(float(near[occ].mean()), 4), "found": round(float(occ[mesh & (sc != 0)].mean()), 4),
            "false_free_2d": round(float(obstacle[f.state == FREE].mean()), 4),
            "false_free_2d_no_obstacle_next_to_it": round(float(deep[f.state == FREE].mean()), 4)}


def ghosts(seq, st, plain, depth) -> dict:
    from sgn.core.camera import backproject
    g = st.grid
    assert (g.lo == plain.grid.lo).all() and (g.shape == plain.grid.shape).all()
    last = {}
    for e in seq.events:
        if e["type"] in ("move", "carry", "remove"):
            for o in e["objects"]:
                last.setdefault(int(o), []).append(int(e["frame"]))
    vol = {o: np.zeros(tuple(g.shape), bool) for o in last}
    hit = {o: np.zeros(tuple(g.shape), bool) for o in last}
    for i, d in depth.items():
        d = np.where(d < g.cfg.max_range_m, d, 0)
        inst, c2w = seq.instance(i), seq.pose(i)
        every = None
        for o, ev in last.items():
            if i < ev[0]:
                if (inst == o).sum() > 50:
                    vol[o] |= cells_of(backproject(d, seq.K, c2w, inst == o), g)
            elif i >= ev[-1]:
                if every is None:
                    every = cells_of(backproject(d[::2, ::2], seq.K / [[2], [2], [1]], c2w, np.ones(d[::2, ::2].shape, bool)), g)
                hit[o] |= every
    left = {o: vol[o] & ~hit[o] for o in last}
    still = lambda s: {o: int((s.grid.score.cpu().numpy()[m] > 0).sum()) for o, m in left.items() if m.any()}
    return {"left_cells": {o: int(m.sum()) for o, m in left.items() if m.any()},
            "ghost_cells": still(st), "ghost_cells_without_clearing": still(plain)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sequences", nargs="+")
    ap.add_argument("--config", default="configs/mapping.yaml")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out")
    a = ap.parse_args()
    for name in a.sequences:
        cfg = load_config(a.config, a.device)
        seq, st, plain, depth = run(name, cfg)
        out = Path(a.out or "outputs/mapping") / name.replace(":", "__")
        out.mkdir(parents=True, exist_ok=True)
        nodes = seq.nodes(0)                                # names.json as main.py writes it, with ground-truth classes
        json.dump({"names": {str(n.tid): {"name": str(nodes.get(n.gt, {}).get("class"))} for n in st.mem.nodes}},
                  open(out / "names.json", "w"), indent=1)
        r = {"sequence": name, "frames": len(st.ms), **st.save(out)}
        if name.startswith("replica:"):
            r.update(against_mesh(seq, st))
        elif seq.events:
            r.update(ghosts(seq, st, plain, depth))
        json.dump(r, open(out / "result.json", "w"), indent=1)
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
