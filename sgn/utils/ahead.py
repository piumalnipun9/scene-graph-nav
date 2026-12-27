"""Work of a generator done ahead of time in a thread: stages of the pipeline overlap, the order of the frames stays."""
from __future__ import annotations

import queue
import threading


def ahead(items, n: int = 1):
    """The same items; up to n finished ones wait for the consumer. An exception in the generator is raised here."""
    q, stop, END = queue.Queue(n), threading.Event(), object()

    def put(x) -> bool:
        while not stop.is_set():
            try:
                q.put(x, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def work():
        try:
            for x in items:
                if not put((x, None)):
                    return
            put((END, None))
        except BaseException as e:
            put((END, e))
    threading.Thread(target=work, daemon=True).start()
    try:
        while True:
            x, err = q.get()
            if err is not None:
                raise err
            if x is END:
                return
            yield x
    finally:
        stop.set()
