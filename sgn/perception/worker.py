"""Perception ahead of the stages that follow: the next frame's masks and features are made while this one is tracked.

  one_by_one   nothing overlaps
  threads      reading images, and perception, each one frame ahead in a thread of this process
  process      the same in a process of its own, and ready() in another: tracking and perception both spend much of their
               time in Python, where the threads of one process wait for each other. The full DINOv3 map stays there
               (record.fmap_full = None).
The records are the same in all three, and come in order.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np

from ..utils.ahead import ahead


@dataclass
class Result:
    record: object                  # FrameRecord
    labels: list
    source_frame: int
    start: float                    # time.perf_counter() when its images were there to be read (one clock for all processes)
    ms: float                       # perception, without reading


def _paced(frames, rate):
    """(frame number, time it is there): at `rate` per second, or as soon as it is asked for."""
    t0 = None
    for k, i in enumerate(frames):
        now = time.perf_counter()
        t0 = now if t0 is None else t0
        due = t0 + k / rate if rate else now
        time.sleep(max(0.0, due - now))
        yield i, due


def _run(seq, stride, cfg, device, overlap, rate):
    from .pipeline import Perception
    per = Perception(cfg, seq, device)
    per.warm_up()

    def reading():
        for i, t in _paced(range(0, seq.n_frames, stride), rate):
            images = per.read(i)
            yield i, getattr(seq, "arrived", t), images         # a live camera: when the image came
    todo = reading()
    for fi, (i, start, images) in enumerate(ahead(todo) if overlap else todo):
        t = time.perf_counter()
        rec, labels = per(fi, i, images)
        yield Result(rec, labels, i, start, 1000 * (time.perf_counter() - t))


def _ready(results, ready):
    for r in results:
        if ready is not None:
            ready(r.record.frame, r.record.detections)
        yield r


# ------------------------------------------------------------------------------------------------------ own processes
def _helper(conn, ready) -> None:
    """ready() for the frames sent here."""
    try:
        conn.send(None)                                 # up and running
        while True:
            frame, dets = conn.recv()
            ready(frame, dets)
            conn.send((frame, dets))
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass


def _packed(results, helper):
    """The records small enough to send, their detections through the helper process."""
    for r in results:
        rec, m = r.record, r.record.masks
        frame, dets = rec.frame, rec.detections
        if helper is not None and dets:
            helper.send((frame, dets))
        bits = None if m is None else (m.shape, np.packbits(m))
        if helper is not None and dets:
            frame, dets = helper.recv()
        yield replace(r, record=replace(rec, frame=frame, detections=dets, fmap_full=None, masks=bits))


def _child(conn, name, roots, stride, cfg, device, rate, helper):
    from ..data.base import open_sequence, set_roots
    try:
        set_roots(**roots)
        if helper is not None:
            helper.recv()                               # the first frame is taken when everything has started
        for r in _packed(ahead(_run(open_sequence(name), stride, cfg, device, True, rate)), helper):
            conn.send(r)
        conn.send(None)
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    except BaseException as e:
        import traceback
        conn.send(RuntimeError(f"perception process: {e!r}\n{traceback.format_exc()}"))


def _from_process(seq, stride, cfg, device, rate, ready):
    import multiprocessing as mp
    from . import pipeline                              # noqa: F401  receiving a record needs it, and it loads slowly
    from ..data.base import ROOTS
    ctx = mp.get_context("spawn")
    here, there = ctx.Pipe(duplex=False)
    near = None
    if ready is not None:
        near, far = ctx.Pipe()
        ctx.Process(target=_helper, args=(far, ready), daemon=True).start()
        far.close()
    p = ctx.Process(target=_child, args=(there, seq.name, dict(ROOTS), stride, cfg, device, rate, near), daemon=True)
    p.start()
    there.close()
    if near is not None:
        near.close()
    try:
        while True:
            try:
                r = here.recv()
            except EOFError:
                raise RuntimeError("the perception process ended early") from None
            if r is None:
                return
            if isinstance(r, Exception):
                raise r
            if r.record.masks is not None:
                shape, bits = r.record.masks
                r.record.masks = np.unpackbits(bits)[:int(np.prod(shape))].reshape(shape).view(bool)
            yield r
    finally:
        here.close()
        p.join(5)
        if p.is_alive():
            p.terminate()


def records(seq, stride: int, cfg, device: str = "cuda", mode: str = "threads", rate: float | None = None, ready=None):
    if mode == "process":
        return ahead(_from_process(seq, stride, cfg, device, rate, ready))
    if mode == "threads":
        return ahead(_ready(_run(seq, stride, cfg, device, True, rate), ready))
    return _ready(_run(seq, stride, cfg, device, False, rate), ready)
