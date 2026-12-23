"""The naming stage: after the tracker has given every detection of a frame its identity, name the tracks that need a
name from this frame's view of them.

    stage = NamingStage(load_config("configs/naming.yaml"))
    for each frame:  ids = tracker.step(frame, dets);  stage.step(record, ids, tracker.mem, labels)
    names = stage.finish(tracker.mem.resolve)        # {track id: {name, conf, frame, hint, view_score}}

A track is named once it has min_hits detections and a view of at least min_view; it is named again only from a view
rename_gain times better than the one behind its name (views.py). With `background`, a worker thread runs the
captioner, so a frame costs the tracker only the cutting of the views.
"""
from __future__ import annotations

import queue
import threading
import time
from collections import Counter

import numpy as np

from .config import NamingConfig
from .views import due, view_score


class NamingStage:
    def __init__(self, cfg: NamingConfig, namer=None):
        self.cfg = cfg
        if namer is None:
            from .namer import Namer
            namer = Namer(cfg)
        self.namer = namer
        self.names: dict[int, dict] = {}            # track id (as the tracker had it when named) -> its name
        self.pending: dict[int, dict] = {}          # being named: the view's score and frame
        self.votes: dict[int, Counter] = {}         # detector class names seen on each track
        self.ms_cut: list[float] = []               # per frame: cutting views (the tracker's thread)
        self.ms_cap: list[float] = []               # per batch: captioning
        self.n, self.n_named = 0, 0
        self.q = queue.Queue()
        self.lock = threading.Lock()
        self.worker = None
        if cfg.background:
            self.worker = threading.Thread(target=self._work, daemon=True)
            self.worker.start()

    # ---------------------------------------------------------------------------------------------------------
    def step(self, record, ids: list[int], mem, labels: list[str] | None = None) -> None:
        """record: perception's FrameRecord (rgb and full-resolution masks); ids: the tracker's identity of each
        detection; labels: the detector's class name of each detection (a hint for the model)."""
        self.n += 1
        if record.masks is None or record.rgb is None:
            return
        t = time.perf_counter()
        nodes = {n.tid: n for n in mem.nodes}
        jobs = []
        for k, raw in enumerate(ids):
            tid = int(mem.resolve(int(raw)))
            if labels is not None:
                self.votes.setdefault(tid, Counter())[labels[k]] += 1
            node = nodes.get(tid)
            if node is None or node.hits < self.cfg.min_hits:
                continue
            score = view_score(record.masks[k])
            with self.lock:
                busy = tid in self.pending
                known = self.names.get(tid)
            if busy or not due(score, known, record.frame.index, self.cfg.min_view, self.cfg.rename_gain,
                               self.cfg.rename_gap):
                continue
            hint = self.votes[tid].most_common(1)[0][0] if tid in self.votes else None
            jobs.append((tid, self.namer.views(record.rgb, record.masks[k]), hint, score, record.frame.index))
            with self.lock:
                self.pending[tid] = {"view_score": score, "frame": record.frame.index}
        self.ms_cut.append(1000 * (time.perf_counter() - t))
        if jobs:
            if self.worker:
                self.q.put(jobs)
            else:
                self._run(jobs)

    def _run(self, jobs) -> None:
        t = time.perf_counter()
        res = self.namer([j[1] for j in jobs], [j[2] for j in jobs])
        with self.lock:
            for (tid, _, hint, score, frame), r in zip(jobs, res):
                self.names[tid] = {"name": r["name"], "caption": r["caption"], "conf": r["conf"], "frame": frame,
                                   "hint": hint, "view_score": score}
                self.pending.pop(tid, None)
                self.n_named += 1
        self.ms_cap.append(1000 * (time.perf_counter() - t))

    def _work(self) -> None:
        while True:
            jobs = self.q.get()
            if jobs is not None:
                self._run(jobs)
            self.q.task_done()
            if jobs is None:
                return

    # ---------------------------------------------------------------------------------------------------------
    def wait(self) -> None:
        """Block until every queued view has a name (tests, offline runs that want repeatable names)."""
        if self.worker:
            self.q.join()

    def finish(self, resolve) -> dict:
        """Wait for the worker; names by final track id. Tracks merged into one object keep the surer name."""
        if self.worker:
            self.q.put(None)
            self.worker.join()
        out = {}
        for tid, v in self.names.items():
            f = int(resolve(tid))
            if f not in out or v["conf"] > out[f]["conf"]:
                out[f] = v
        return out

    def timing(self) -> dict:
        med = lambda x: round(float(np.median(x)), 1) if x else None
        return {"named": self.n_named, "naming_cut_ms_median": med(self.ms_cut), "naming_batch_ms_median": med(self.ms_cap)}
