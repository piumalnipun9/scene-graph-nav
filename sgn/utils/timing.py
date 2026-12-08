"""Per-stage wall-clock timing (CUDA-synchronised when a GPU is in use)."""
from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager


class Timer:
    def __init__(self, cuda: bool = False):
        self.total, self.count, self.cuda = defaultdict(float), defaultdict(int), cuda

    @contextmanager
    def __call__(self, name: str):
        if self.cuda:
            import torch
            torch.cuda.synchronize()
        t = time.perf_counter()
        yield
        if self.cuda:
            import torch
            torch.cuda.synchronize()
        self.total[name] += time.perf_counter() - t
        self.count[name] += 1

    def summary(self) -> dict:
        return {k: {"seconds": round(v, 2), "ms_per_call": round(1e3 * v / self.count[k], 1)} for k, v in self.total.items()}
