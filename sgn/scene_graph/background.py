"""Names and relations while tracking goes on, in a process of their own that tracking never waits for.

    bg = Background(naming_cfg, relations_cfg, device="cuda:1")        # either config may be None
    room = RoomProcess(structure, mapper, share=bg.surfaces)
    per frame, after tracking:  share = bg.step(record, ids, memory, labels);  room.tracks(ids, memory, share)
    any time:   bg.names, bg.relations                                  # as far as they are; for SceneGraphStage.graph()
    at the end: bg.finish(memory, structure)

Only confirmed tracks are looked at.
  names       a track is named once, from its best view so far, and again when a much better view comes (naming/views.py)
  relations   a frame is scored when it shows a track that is new or has moved, and every refresh_s seconds
While the process is busy, views and frames wait or are passed over: names and relations come later, tracking does not.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import queue
import threading
import time
from collections import Counter

import numpy as np

from ..core.structures import one_per_track
from ..naming.views import due, view_score

CONFIRMED = 1                               # sgn.tracking.memory
AHEAD = 3                                   # frames with a new or moved track that may wait to be scored


def _visible(device: str) -> str | None:
    """CUDA_VISIBLE_DEVICES that makes `device` the only GPU of a child process; None: leave it."""
    if ":" not in device:
        return None
    k, seen = int(device.split(":")[1]), os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = seen.split(",") if seen else None
    if ids is not None and k >= len(ids):
        raise ValueError(f"background device {device}: only {len(ids)} GPUs are visible (CUDA_VISIBLE_DEVICES={seen})")
    return ids[k] if ids else str(k)


# ---------------------------------------------------------------------------------------------------- the process
def _unpack(bits, shape) -> np.ndarray:
    return np.unpackbits(bits)[:int(np.prod(shape))].reshape(shape).view(bool)


def _child(conn, surfaces, visible, ncfg, rcfg, dino) -> None:
    if visible is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible
    os.nice(5)
    try:
        namer, rel = None, None
        if ncfg is not None:
            from ..naming.namer import Namer
            namer = Namer(ncfg)
            m = np.zeros((480, 640), bool)
            m[100:300, 100:300] = True
            namer([namer.views(np.zeros((480, 640, 3), np.uint8), m)], [None])          # the first call is slow
        if rcfg is not None:
            from ..relations.backbone import DinoV3
            from ..relations.infer import RelateAnything3D
            rel = RelateAnything3D(head=os.path.expanduser(rcfg.head), device=rcfg.device, structure=False,
                                   backbone=DinoV3(dino, device=rcfg.device))
            rel.cues.refresh = 1                            # frames are far apart here
            rel.backbone.feature_map(np.zeros((480, 640, 3), np.uint8))
        room = queue.Queue()                                # emptied at once, so that the room process never waits

        def listen():
            try:
                while True:
                    room.put(surfaces.recv())
            except (EOFError, OSError):
                pass
        threading.Thread(target=listen, daemon=True).start()
        conn.send(("ready", None))
        while True:
            what, x = conn.recv()
            t = time.perf_counter()
            if what == "names":
                views = [namer.views(rgb, _unpack(bits, rgb.shape[:2])) for _, rgb, bits, _ in x]
                res = namer(views, [hint for *_, hint in x])
                conn.send(("names", ([tid for tid, *_ in x], res, 1000 * (time.perf_counter() - t))))
            elif what == "relations":
                fi, ids, bits, shape, points, rgb, depth, K, c2w = x
                s = room.get(timeout=60)
                if s.frame != fi:
                    raise RuntimeError(f"walls of frame {s.frame} came for frame {fi}")
                t = time.perf_counter()
                rel.structure = s
                r = rel.frame(rgb, _unpack(bits, shape), ids, depth=depth, K=K, c2w=c2w, points=points, regions=s.regions)
                rel.reset_records(keep_count=True)
                conn.send(("relations", (fi, r["sub"], r["obj"], r["scores"], s.light(), 1000 * (time.perf_counter() - t))))
            elif what == "stop":
                return
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass
    except BaseException as e:
        import traceback
        conn.send(("error", f"names and relations process: {e!r}\n{traceback.format_exc()}"))


# ---------------------------------------------------------------------------------------------------- tracking's side
class Background:
    def __init__(self, naming=None, relations=None, device: str = "cuda", refresh_s: float = 1.0, names_at_once: int = 8,
                 dino: str | None = None, start: bool = True):
        """device: cuda = the GPU of tracking, cuda:1 = the second visible one. names_at_once: tracks named in one go;
        relations wait that long. dino: the DINOv3 model perception uses (relations need the map of their frame)."""
        self.ncfg, self.refresh_s, self.at_once = naming, refresh_s, names_at_once
        self.names: dict[int, dict] = {}            # track -> {name, caption, conf, frame, hint, view_score}
        self.heard: dict[int, list] = {}            # track -> all the names it was given, in order
        self.best: dict[int, dict] = {}             # track -> its best view since it was named
        self.asked: dict[int, dict] = {}            # being named
        self.votes: dict[int, Counter] = {}
        self.scored: dict[int, object] = {}         # track -> its voxel model (a new one = it moved) when last scored
        self.relations = None
        if relations is not None:
            from ..relations.stage import RelationEdges
            self.relations = RelationEdges(relations)
        self.open, self.last, self.n_alias = 0, -1e9, 0     # frames being scored; when the last one was asked for
        self.confirmed: dict[int, float] = {}
        self.ms_names, self.ms_step, self.waits, self.n_named = [], [], {"name": {}, "relations": {}}, 0
        self.asked_at: dict[int, list] = {}         # frame -> its tracks
        self.surfaces = None
        if start:
            ctx = mp.get_context("spawn")
            self.conn, there = ctx.Pipe()
            read, self.surfaces = ctx.Pipe(duplex=False)
            self.p = ctx.Process(target=_child, args=(there, read, _visible(device), naming, relations, dino), daemon=True)
            self.p.start()
            there.close()
            read.close()
            self.out = queue.Queue()
            threading.Thread(target=self._send, daemon=True).start()
            self._receive(None)

    # ------------------------------------------------------------------------------------------------ messages
    def _send(self) -> None:
        try:
            while True:
                self.conn.send_bytes(self.out.get())
        except (BrokenPipeError, OSError):              # _receive() reports it
            pass

    def _ask(self, what: str, x) -> None:
        self.out.put(pickle.dumps((what, x), protocol=5))       # now: the tracker goes on changing its objects

    def _poll(self) -> bool:
        return self.conn.poll()

    def _receive(self, mem) -> None:
        try:
            what, x = self.conn.recv()
        except EOFError:
            raise RuntimeError("the names and relations process ended early") from None
        self._take(what, x, mem)

    def _take(self, what: str, x, mem) -> None:
        now = time.perf_counter()
        if what == "error":
            raise RuntimeError(x)
        if what == "names":
            tids, res, ms = x
            self.ms_names.append(ms / len(tids))
            for t, r in zip(tids, res):
                v = self.asked.pop(t)
                self.n_named += 1
                t = int(mem.resolve(t))
                self._give(t, {**{k: r[k] for k in ("name", "caption", "conf")}, "frame": v["frame"], "hint": v["hint"],
                               "view_score": v["view_score"]})
                self.waits["name"].setdefault(t, now - self.confirmed.get(t, now))
        elif what == "relations":
            fi, sub, obj, scores, room, ms = x
            self.open -= 1
            self.relations.add(fi, sub, obj, scores, ms)
            self.relations.rel.structure = room
            for t in self.asked_at.pop(fi):
                self.waits["relations"].setdefault(t, now - self.confirmed.get(t, now))

    def _give(self, t: int, name: dict) -> None:
        if name["name"] and name["name"] not in self.heard.setdefault(t, []):
            self.heard[t].append(name["name"])
        old = self.names.get(t)
        if old is None or name["view_score"] >= old["view_score"]:
            self.names[t] = name

    # ------------------------------------------------------------------------------------------------ per frame
    def step(self, record, ids: list[int], mem, labels: list[str] | None = None) -> bool:
        """After tracking. True: the room process has to share this frame's walls (RoomProcess.tracks)."""
        t0 = time.perf_counter()
        while self._poll():
            self._receive(mem)
        if len(mem.alias) != self.n_alias:
            self._merged(mem)
        if record.masks is None or record.rgb is None:
            return False
        nodes = {n.tid: n for n in mem.nodes if n.state == CONFIRMED}
        cur = [int(mem.resolve(int(i))) for i in ids]
        whole = one_per_track(cur, record.masks)
        seen = [k for k in whole if cur[k] in nodes]
        for k in seen:
            self.confirmed.setdefault(cur[k], t0)
        if self.ncfg is not None:
            if labels is not None:
                for k in whole:
                    self.votes.setdefault(cur[k], Counter())[labels[k]] += 1
            for k in seen:
                self._view(cur[k], record, k)
            if not self.asked:
                self._ask_names([t for t, v in self.best.items() if t in nodes and self._due(t, v, record.frame.index)])
        share = self.relations is not None and self._ask_relations(record, cur, seen, nodes, t0)
        self.ms_step.append(1000 * (time.perf_counter() - t0))
        return share

    def _merged(self, mem) -> None:
        """Tracks that became one: one name (the surer), one best view."""
        self.n_alias = len(mem.alias)
        for d, better in ((self.names, "conf"), (self.best, "view_score")):
            for t in [t for t in d if int(mem.resolve(t)) != t]:
                v, r = d.pop(t), int(mem.resolve(t))
                if r not in d or v[better] > d[r][better]:
                    d[r] = v
        for t in [t for t in self.heard if int(mem.resolve(t)) != t]:
            more, mine = self.heard.pop(t), self.heard.setdefault(int(mem.resolve(t)), [])
            mine += [x for x in more if x not in mine]
        for t in [t for t in self.votes if int(mem.resolve(t)) != t]:
            self.votes.setdefault(int(mem.resolve(t)), Counter()).update(self.votes.pop(t))

    def _view(self, t: int, record, k: int) -> None:
        score = view_score(record.masks[k])
        old = max((d[t]["view_score"] for d in (self.best, self.names, self.asked) if t in d), default=0)
        if score >= self.ncfg.min_view and score > old:
            self.best[t] = {"view_score": score, "frame": record.frame.index, "rgb": record.rgb,
                            "mask": np.packbits(record.masks[k])}

    def _due(self, t: int, v: dict, fi: int) -> bool:
        c = self.ncfg
        return due(v["view_score"], self.names.get(t), fi, c.min_view, c.rename_gain, c.rename_gap)

    def _ask_names(self, tids) -> None:
        """The best views of some tracks, those without a name first, then the clearest."""
        jobs = []
        for t in sorted(tids, key=lambda t: (t in self.names, -self.best[t]["view_score"]))[:self.at_once]:
            v = self.best.pop(t)
            v["hint"] = self.votes[t].most_common(1)[0][0] if t in self.votes else None
            jobs.append((t, v.pop("rgb"), v.pop("mask"), v["hint"]))
            self.asked[t] = v
        if jobs:
            self._ask("names", jobs)

    def _ask_relations(self, record, cur, seen, nodes, now) -> bool:
        new = [cur[k] for k in seen if self.scored.get(cur[k]) is not nodes[cur[k]].vox]
        if not seen or not (self.open < AHEAD if new else self.open == 0 and now - self.last >= self.refresh_s):
            return False
        f, m = record.frame, record.masks[seen]
        tids = [cur[k] for k in seen]
        self._ask("relations", (f.index, tids, np.packbits(m), m.shape, {t: nodes[t].V for t in tids}, record.rgb,
                                record.depth, f.K, f.c2w))
        self.scored.update({t: nodes[t].vox for t in tids})
        self.asked_at[f.index] = tids
        self.open, self.last = self.open + 1, now
        return True

    # ------------------------------------------------------------------------------------------------ at the end
    def finish(self, mem, structure=None) -> None:
        """Wait for what was asked for, and name the tracks that still have no name. structure: the finished one."""
        self.at_end = {"names": len(self.names), "best": len(self.best)}
        while True:
            while self.asked or self.open:
                self._receive(mem)
            self._merged(mem)
            left = [t for t in self.best if t not in self.names]
            if not left:
                break
            self._ask_names(left)
        if self.relations is not None and structure is not None:
            self.relations.rel.structure = structure
        self._ask("stop", None)
        self.p.join(5)

    def timing(self) -> dict:
        med = lambda x, k=1: round(float(np.median(list(x))), k) if len(x) else None
        out = {"background_step_ms_median": med(self.ms_step, 2)}
        if self.ncfg is not None:
            out.update(named=self.n_named, named_while_tracking=self.at_end["names"], name_ms_median=med(self.ms_names),
                       name_wait_s_median=med(self.waits["name"].values(), 2))
        if self.relations is not None:
            w = list(self.waits["relations"].values())
            out.update(relations_wait_s_median=med(w, 2), relations_wait_s_max=round(max(w), 2) if w else None)
        return out
