"""Scene graph stage: watches the tracker's memory and puts the other stages' results together, at any time.

Every object has a list of places: where it was, from which frame to which. A relation between two objects holds now only
if it was seen while both were where they are now, so a book carried from the cabinet to the desk is not "on cabinet" any
more, however often it was seen there. What held at the old place goes into the log.

    stage = SceneGraphStage(load_config("configs/scene_graph.yaml"))
    for each frame:  ids = tracker.step(frame, dets);  relations.step(...);  stage.step(frame.index, tracker.mem)
    graph = stage.graph(tracker.mem, relations, names, labels, hits)       # SceneGraph
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .config import SceneGraphConfig
from .graph import GONE, PRESENT, SUPPORT, Edge, Node, SceneGraph

FLOOR = 1_000_000                           # sgn.structure
DORMANT = 2                                 # sgn.tracking.memory
EVER = 1 << 60


@dataclass
class Place:
    since: int                              # processed frames: first and last one it was seen here
    until: int
    lo: np.ndarray                          # [3] bounds of its shape
    hi: np.ndarray

    @property
    def center(self) -> np.ndarray:
        return (self.lo + self.hi) / 2


class SceneGraphStage:
    def __init__(self, cfg: SceneGraphConfig | None = None):
        self.cfg = cfg or SceneGraphConfig()
        self.places: dict[int, list[Place]] = {}
        self.vox: dict[int, object] = {}            # the voxel model each track had last frame
        self.n_events = 0
        self.states: dict[int, list] = {}           # track -> [(frame, "dormant" | "revived")]
        self.ms: list[float] = []

    # ------------------------------------------------------------------------------------------------ per frame
    def step(self, fi: int, mem) -> None:
        t = time.perf_counter()
        self._watch(fi, mem)
        self.ms.append(1000 * (time.perf_counter() - t))

    def timing(self) -> dict:
        return {"graph_step_ms_median": round(float(np.median(self.ms)), 2) if self.ms else None}

    def _watch(self, fi: int, mem) -> None:
        now = {n.tid: n for n in mem.nodes}
        joined = {}
        for t in [t for t in self.places if t not in now]:              # merged into another track, or deleted
            r, old = mem.resolve(t), self.places.pop(t)
            self.vox.pop(t, None)
            if r in now:
                joined.setdefault(r, []).extend(old)
                self.states.setdefault(r, []).extend(self.states.pop(t, []))
        for t, n in now.items():
            if n.last_seen != fi and t in self.places and t not in joined:
                continue
            pts = np.asarray(n.V, float)
            lo, hi = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
            mine = self.places.setdefault(t, [])
            if t in joined:                                             # the newer track's places follow its own
                mine[:] = sorted(mine + joined[t], key=lambda p: p.since)
            elif not mine or self.vox.get(t) is not n.vox:              # the tracker started its shape afresh
                mine.append(Place(n.born if not mine else fi, fi, lo, hi))
            mine[-1].lo, mine[-1].hi, mine[-1].until = lo, hi, n.last_seen
            self.vox[t] = n.vox
        for f, t, e in mem.events[self.n_events:]:
            if e in ("dormant", "revived"):
                self.states.setdefault(mem.resolve(t), []).append((f, e))
        self.n_events = len(mem.events)

    def stays(self, t: int) -> list[Place]:
        """The object's places, joined where it did not really move (one more partial view can shift a centre)."""
        out = []
        for p in self.places.get(t, []):
            if out:
                q = out[-1]
                far = float(np.linalg.norm(p.center - q.center))
                size = float(np.linalg.norm(np.maximum(p.hi - p.lo, q.hi - q.lo)))
                if far <= max(self.cfg.move_m, self.cfg.move_rel * size):
                    out[-1] = Place(q.since, max(p.until, q.until), p.lo, p.hi)
                    continue
            out.append(p)
        return out

    # ------------------------------------------------------------------------------------------------ the graph
    def graph(self, mem, relations=None, names: dict | None = None, labels: dict | None = None,
              hits: dict | None = None, frames=None, log: bool = True) -> SceneGraph:
        """names, labels, hits: {track id: ...}, ids after merges; frames: source frame number of each processed frame.
        log: also list what changed; without it the graph is made several times faster."""
        names, labels = names or {}, labels or {}
        src = (lambda f: int(frames[f])) if frames is not None else int
        g = SceneGraph()
        stays = {}
        held = getattr(mem, "held", set)()                              # may be stray outlines on a larger object: not yet
        for n in sorted(mem.nodes, key=lambda n: n.tid):
            t = n.tid
            h = (hits or {}).get(t, n.hits)
            if h < self.cfg.min_hits or t not in self.places or t in held:
                continue
            stays[t] = s = self.stays(t)
            p = s[-1]
            g.nodes[t] = Node(t, names.get(t) or labels.get(t) or f"object {t}", labels.get(t, ""),
                              state=GONE if n.state == DORMANT else PRESENT, center=_r(p.center), size=_r(p.hi - p.lo),
                              first_seen=src(s[0].since), last_seen=src(n.last_seen), hits=int(h), moves=len(s) - 1)
        present = {t for t in g.nodes if g.nodes[t].state == PRESENT}
        if relations is not None:
            span = {t: (stays[t][-1].since, EVER) for t in present}
            g.edges = self._edges(relations, mem.resolve, span)
            if self.cfg.geometry:
                g.edges += self._under({n.tid: n.V for n in mem.nodes if n.tid in present}, g, relations)
            for e in g.edges:
                self._structure(g, relations, e.object)
        if log:
            self._log(g, mem, relations, stays, src)
        return g

    @staticmethod
    def _structure(g, relations, i: int) -> None:
        if i not in g.nodes:
            place = getattr(relations, "place", lambda i: None)(i)
            g.nodes[i] = Node(i, relations.structure_name(i), relations.structure_name(i), kind="structure",
                              **({"center": place[0], "size": place[1]} if place else {}))

    @staticmethod
    def _edges(relations, resolve, span: dict[int, tuple[int, int]]) -> list[Edge]:
        """Edges among the objects in `span` (and floor / walls), from the frames inside both objects' spans."""
        found = [Edge(e["subject"], e["relation"], e["object"], e["score"])
                 for e in relations.edges(resolve, span=span)]
        best = {}                                           # one place per object: its surest support
        for e in sorted(found, key=lambda e: -e.score):
            if e.relation in SUPPORT and e.subject not in best:
                i, up = e.object, {e.subject}               # and no circles (a on b on a)
                while i in best and i not in up:
                    up.add(i)
                    i = best[i].object
                if i not in up:
                    best[e.subject] = e
        return sorted([*best.values(), *(e for e in found if e.relation == "near")],
                      key=lambda e: (e.subject, e.relation, e.object))

    def _under(self, shapes: dict, g, relations) -> list[Edge]:
        """For objects without a support: the floor or the object whose surface is right under most of their lowest points."""
        c, out = self.cfg, []
        floor = relations.floor_z if relations.structure_name(FLOOR) else None
        shapes = {t: np.asarray(v, float) for t, v in shapes.items()}
        box = {t: (v.min(0), v.max(0)) for t, v in shapes.items()}
        for t in sorted(shapes):
            if g.support(t) is not None:
                continue
            v = shapes[t]
            z = np.percentile(v[:, 2], 2)
            low = v[v[:, 2] <= z + max(0.03, 0.15 * np.ptp(v[:, 2]))]
            a, b = low.min(0), low.max(0)
            best = (c.contact_share, None)
            if floor is not None and abs(z - floor) <= c.contact_m:
                best = (1.0, FLOOR)
            for o, w in shapes.items():
                cell = 1.5 * max(float(self.vox[o].s), 0.03)               # its shape has one point per voxel
                lo, hi = box[o]
                if o == t or lo[2] > z + c.contact_m or hi[2] < z - c.contact_m or \
                        (lo[:2] > b[:2] + cell).any() or (hi[:2] < a[:2] - cell).any():     # nowhere near
                    continue
                w = w[np.abs(w[:, 2] - z) <= c.contact_m]
                if not len(w) or self._rests_on(g, o, t, out):
                    continue
                d = np.linalg.norm(low[:, None, :2] - w[None, :, :2], axis=-1).min(1)
                share = float((d <= cell).mean())
                if share > best[0] or (share == best[0] and best[1] is None):
                    best = (share, o)
            if best[1] is not None:
                out.append(Edge(t, "on", best[1], round(best[0], 3), "geometry"))
        return out

    @staticmethod
    def _rests_on(g, a: int, b: int, more: list) -> bool:
        """Does a stand on b, directly or through others?"""
        up = {e.subject: e.object for e in [*g.edges, *more] if e.relation in SUPPORT}
        seen = set()
        while a in up and a not in seen:
            seen.add(a)
            a = up[a]
            if a == b:
                return True
        return False

    def _log(self, g, mem, relations, stays, src) -> None:
        def place(t, k):
            """What object t was on during its k-th stay, with everything else where it was at that time."""
            p, out = stays[t][k], {"center": _r(stays[t][k].center)}
            if relations is not None:
                span = {t: (p.since, p.until)}
                for o in stays:                             # the stay of o that overlaps longest with this one
                    if o != t:
                        q = max(stays[o], key=lambda q: min(p.until, q.until) - max(p.since, q.since))
                        last = EVER if q is stays[o][-1] and g.nodes[o].state == PRESENT else q.until
                        span[o] = (q.since, last)
                e = next((e for e in self._edges(relations, mem.resolve, span) if e.subject == t and e.relation in SUPPORT), None)
                if e is not None:
                    self._structure(g, relations, e.object)
                    out.update(relation=e.relation, object=e.object)
            return out

        log = []
        for t, s in stays.items():
            log.append((s[0].since, {"event": "seen", "id": t}))
            for k in range(1, len(s)):
                log.append((s[k].since, {"event": "moved", "id": t, "from": place(t, k - 1), "to": place(t, k)}))
            starts = {p.since for p in s[1:]}
            gone = False
            for f, e in sorted(self.states.get(t, [])):
                if e == "dormant" and not gone:
                    k = max(i for i, p in enumerate(s) if p.since <= f)
                    log.append((f, {"event": "gone", "id": t, "from": place(t, k)}))
                    gone = True
                elif e == "revived" and gone:
                    if f not in starts:
                        log.append((f, {"event": "back", "id": t}))
                    gone = False
        g.log = [{"frame": src(f), **x} for f, x in sorted(log, key=lambda x: (x[0], x[1]["id"]))]


def _r(v) -> list:
    return [round(float(x), 3) for x in v]
