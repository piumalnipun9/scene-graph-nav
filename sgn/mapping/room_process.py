"""Walls, floor and map in a process of their own, beside tracking.

    room = RoomProcess(structure, mapper)            # mapper may be None: surfaces only
    per frame:  room.frame(record)                   # before tracking: walls and floor are worked on while it tracks
                room.tracks(ids, memory)             # after tracking: the objects as they are now
    any time:   room.map()                           # the map after the last frame handed over (SceneMap)
    at the end: structure, mapper = room.finish()

The results are those of structure.step() and mapper.step() called after each frame. The queue is short: a room process
that falls behind makes the caller wait, frames are never dropped.
"""
from __future__ import annotations

import multiprocessing as mp
import pickle
import queue
import threading
from types import SimpleNamespace

from ..structure.structure import DS

WAITING = 2                         # frames handed over and not finished


def _child(conn, structure, mapper) -> None:
    last, failed = None, None
    conn.send(None)                                     # up and running
    while True:
        try:
            what, x = conn.recv()
        except (EOFError, KeyboardInterrupt):
            return
        try:
            if failed is not None and what != "stop":
                x = None
            elif what == "frame":
                depth, K, c2w, last = x
                covered = None if last is None else last.any(0)
                structure.frame(depth, K, c2w, None if covered is None else covered.repeat(DS, 0).repeat(DS, 1))
            elif what == "tracks" and mapper is not None:
                ids, nodes, K, c2w = x
                mapper.step(K, c2w, last, ids, SimpleNamespace(nodes=nodes, resolve=lambda i: i))
        except Exception as e:
            import traceback
            failed = f"room process: {e!r}\n{traceback.format_exc()}"
        try:
            if what == "tracks":
                conn.send(failed)
            elif what == "map":
                conn.send(failed or mapper.map())
            elif what == "stop":
                conn.send(failed or (structure, mapper))
                return
        except Exception as e:                          # e.g. no floor seen yet: map() raises, the process goes on
            conn.send(f"room process: {e!r}")


class RoomProcess:
    def __init__(self, structure, mapper=None):
        ctx = mp.get_context("spawn")
        self.conn, there = ctx.Pipe()
        self.p = ctx.Process(target=_child, args=(there, structure, mapper), daemon=True)
        self.p.start()
        there.close()
        self._answer()                                  # it takes seconds to start: not while frames come in
        self.open = 0
        self.out = queue.Queue()                        # a pipe holds little: a thread waits for the reader, not the caller
        threading.Thread(target=self._send, daemon=True).start()

    def _send(self) -> None:
        try:
            while True:
                self.conn.send_bytes(self.out.get())
        except (BrokenPipeError, OSError):              # _answer() reports it
            pass

    def _put(self, what: str, x) -> None:
        self.out.put(pickle.dumps((what, x), protocol=5))       # now: the tracker goes on changing its objects

    def _answer(self):
        try:
            x = self.conn.recv()
        except EOFError:
            raise RuntimeError("the room process ended early") from None
        if isinstance(x, str):
            raise RuntimeError(x)
        return x

    def frame(self, record) -> None:
        while self.open >= WAITING:
            self._answer()
            self.open -= 1
        m, f = record.masks, record.frame
        # both stages look at the masks at every DS-th pixel only
        masks = m[:, DS // 2::DS, DS // 2::DS].copy() if m is not None and len(m) else None
        self._put("frame", (record.depth, f.K, f.c2w, masks))
        self.cam = f.K, f.c2w

    def tracks(self, ids, mem) -> None:
        nodes = [SimpleNamespace(tid=n.tid, state=n.state, hits=n.hits, V=n.V, vox=n.vox) for n in mem.nodes]
        self._put("tracks", ([mem.resolve(int(i)) for i in ids], nodes, *self.cam))
        self.open += 1

    def _wait(self) -> None:
        while self.open:
            self._answer()
            self.open -= 1

    def map(self):
        self._wait()
        self._put("map", None)
        return self._answer()

    def finish(self) -> tuple:
        self._wait()
        self._put("stop", None)
        out = self._answer()
        self.p.join(5)
        return out
