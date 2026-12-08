"""Run perception over sequences and save detection caches (sgn/data/cache.py), for benchmarks and sweeps.

  python scripts/build_cache.py living_room_s0_ep005 --stride 3 [--out <dir>] [--segmentation gt]
Files: <out>/<sequence>_dinov3-vits16plus_672_s<stride>.npz (+ _siglip.npy, _fmap.npy).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from main import perceive
    from sgn.data.base import file_name, open_sequence, set_roots
    from sgn.data.cache import CacheWriter
    from sgn.perception.config import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("sequences", nargs="+")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--segmentation")
    ap.add_argument("--out", default="outputs/cache")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    set_roots(**(cfg.get("paths") or {}))
    pcfg = load_config(cfg.get("perception_config"))
    if a.segmentation:
        pcfg.segmentation.backend = a.segmentation
        pcfg.segmentation.params = dict(yaml.safe_load(open(cfg["perception_config"]))["segmentation"].get(a.segmentation) or {})
    for name in a.sequences:
        seq, w = open_sequence(name), CacheWriter()
        for _ in perceive(seq, a.stride, pcfg, cfg.get("device", "cuda"), w):
            pass
        path = f"{a.out}/{file_name(name)}_dinov3-vits16plus_{pcfg.features.dino_size}_s{a.stride}.npz"
        w.save(path, seq.K, seq.H, seq.W, pcfg.features.quarter, a.stride, seq.events)
        print(name, "->", path, flush=True)


if __name__ == "__main__":
    main()
