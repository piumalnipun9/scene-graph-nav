"""Exploring, planning again on the way, and commands: a simple robot in a made-up flat that starts without a map."""
import numpy as np

from sgn.live.commands import matching, parse
from sgn.live.pilot import Driver, Pilot
from sgn.mapping import FREE, OCCUPIED, UNKNOWN, Grid2D, SceneMap
from sgn.navigation import NavigationConfig
from sgn.navigation.astar import line_cells
from sgn.scene_graph.graph import Node, SceneGraph

S, N = 0.05, 160                    # an 8 x 8 m flat
X, Y = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")


def _flat():
    """Two rooms, a doorway 1 m wide between them; track 7 stands in the far corner of the second one."""
    w = np.zeros((N, N), bool)
    w[[0, -1]] = w[:, [0, -1]] = True
    w[80, :100] = w[80, 120:] = True
    own = np.full((N, N), -1, np.int32)
    own[140:150, 10:20] = 7
    return w | (own >= 0), own


class Pose:
    def __init__(self, t, x, y, yaw):
        self.t, self.p, self.yaw, self.R = t, np.array([x, y, 0.32]), yaw, np.eye(3)


class World:
    """The robot, and the map its camera would give: 90 degrees wide, 4 m far, blind closer than 1.1 m."""

    def __init__(self):
        self.solid, self.own = _flat()
        self.seen = np.zeros((N, N), bool)
        self.x, self.v, self.t = np.array([1.5, 1.5, 0.5]), np.zeros(3), 0.0
        self.closest = 9.0

    def pose(self):
        return Pose(self.t, *self.x)

    def drive(self, forward, turn, left=0.0):
        self.v += 0.3 * (np.array([forward, left, turn]) - self.v)
        c, s = np.cos(self.x[2]), np.sin(self.x[2])
        self.x = self.x + 0.05 * np.array([c * self.v[0] - s * self.v[1], s * self.v[0] + c * self.v[1], self.v[2]])
        self.t += 0.05
        d = np.hypot((X + 0.5) * S - self.x[0], (Y + 0.5) * S - self.x[1])
        self.closest = min(self.closest, d[self.solid].min())
        return self.pose()

    def look(self):
        me = np.floor(self.x[:2] / S).astype(int)
        dx, dy = (X + 0.5) * S - self.x[0], (Y + 0.5) * S - self.x[1]
        d, a = np.hypot(dx, dy), np.abs((np.arctan2(dy, dx) - self.x[2] + np.pi) % (2 * np.pi) - np.pi)
        rim = (d < 4) & (d > 3.9) & (a < np.pi / 4) | (a < np.pi / 4) & (d < 4) & ((X % (N - 1) == 0) | (Y % (N - 1) == 0))
        for c in np.argwhere(rim):
            line = line_cells(me, c)
            line = line[np.argsort(((line - me) ** 2).sum(1))]
            hit = self.solid[tuple(line.T)]
            line = line[:np.argmax(hit) + 1] if hit.any() else line
            line = line[((line - me) ** 2).sum(1) * S * S > 1.1 ** 2]
            self.seen[tuple(line.T)] = True
        i = np.argwhere(self.seen)
        if not len(i):
            return None
        lo, hi = i.min(0), i.max(0) + 1
        cut = tuple(slice(a, b) for a, b in zip(lo, hi))
        st = np.where(self.seen, np.where(self.solid, OCCUPIED, FREE), UNKNOWN).astype(np.int8)
        c = np.argwhere(self.seen & self.solid)
        g = Grid2D(st[cut], np.where(self.seen, self.own, -1)[cut], lo * S, S, 0.0, np.eye(3))
        return SceneMap(g, np.c_[(c + 0.5) * S, np.full(len(c), 0.5)], np.full(len(c), S), self.own[tuple(c.T)], self.x)


def _run(w, p, until=600, each=None):
    n = 0
    while p.goal is not None and w.t < until:
        p.d.step()
        p.tick()
        if n % 10 == 0:
            m = w.look()
            if m is not None:
                p.map(m)
        if each:
            each(w, p)
        n += 1


def _new():
    w = World()
    return w, Pilot(Driver(w), NavigationConfig())


def test_explores_a_flat_it_has_never_seen():
    w, p = _new()
    p.set({"id": 1, "kind": "explore"})
    _run(w, p)
    assert p.state == "done", (p.state, p.text, p.log[-5:])
    free = np.argwhere(~w.solid)
    g = p.planner.m
    c = g.to_cell(np.c_[(free + 0.5) * S, np.zeros(len(free))])
    ok = ((c >= 0) & (c < g.state.shape)).all(1)
    known = np.zeros(len(free), bool)
    known[ok] = g.state[tuple(c[ok].T)] != UNKNOWN          # seen, or the floor it woke up on, too close for its camera
    d = np.hypot(*((free + 0.5) * S - 1.5).T)
    assert known.mean() > 0.97 and w.seen[tuple(free[d > 1.2].T)].mean() > 0.95, (known.mean(), w.seen[tuple(free[d > 1.2].T)].mean())
    assert w.closest > 0.18, w.closest


def test_goes_to_an_object_behind_a_doorway():
    w, p = _new()
    p.set({"id": 1, "kind": "object", "track": 7})      # not on the map yet: it has to look for a way
    _run(w, p)
    assert p.state == "arrived" and np.hypot(w.x[0] - 7.25, w.x[1] - 0.75) < 1.2, (p.state, w.x)


def test_sets_off_before_it_has_looked_all_round_but_not_blindly():
    w, p = _new()
    seen = {}

    def first(w, p):
        if p.planner is not None and "half" not in seen:
            g = p.planner.m
            back, front = ([1.5 + k * 0.8 * np.cos(0.5), 1.5 + k * 0.8 * np.sin(0.5), 0] for k in (-1, 1))
            seen["half"] = [int(g.state[tuple(g.to_cell(np.array(q)))]) for q in (back, front)]
        if p.leg is not None and p.leg["kind"] == "final" and "t" not in seen:
            seen["t"] = w.t
    p.set({"id": 1, "kind": "point", "point": [3.5, 2.6, 0]})
    _run(w, p, each=first)
    assert seen["half"] == [UNKNOWN, FREE], seen          # behind it: not looked at yet
    assert p.state == "arrived" and seen["t"] < 3, (p.state, seen)


def test_plans_again_when_something_is_put_in_the_way():
    w, p = _new()
    p.set({"id": 1, "kind": "explore"})
    _run(w, p)
    far = max(([1.5, 1.5, 0], [6.5, 6.5, 0], [1.5, 6.5, 0]), key=lambda q: np.hypot(*(w.x[:2] - q[:2])))
    p.set({"id": 2, "kind": "point", "point": far})
    put = []

    def block(w, p):
        if not put and p.leg is not None and p.leg["kind"] == "final" and len(p.d.ahead()) > 60:
            a = p.d.ahead()[30]                         # 1.5 m further on
            put.append(a)
            w.solid |= np.hypot((X + 0.5) * S - a[0], (Y + 0.5) * S - a[1]) < 0.2
    w.closest = 9.0
    _run(w, p, until=w.t + 300, each=block)
    assert put and p.state == "arrived" and any(e == "blocked" for _, e, _ in p.log), (put, p.state, p.log[-6:])
    assert w.closest > 0.18, w.closest


def test_stands_still_without_new_maps():
    w, p = _new()
    p.set({"id": 1, "kind": "explore"})
    _run(w, p, each=lambda w, p: setattr(w, "ok", p.leg is not None and p.leg["kind"] == "edge") or (w.ok and setattr(w, "t", 1e6)))
    p.d.map_at = -1e9
    for _ in range(60):
        p.d.step()
    a = w.x.copy()
    for _ in range(60):
        p.d.step()
    assert p.d.held and np.abs(w.x - a).max() < 1e-3


def test_looks_the_other_way_round_when_it_cannot_turn():
    """Its legs are against something on the left side: it must not wait there for long, and still see the room."""
    class Wedged(World):
        def drive(self, forward, turn, left=0.0):
            before, p = self.x[2], super().drive(forward, turn, left)
            if self.x[2] > 0.8 and self.x[2] > before:
                self.x[2] = p.yaw = before
            return p
    w = Wedged()
    d = Driver(w)
    p = Pilot(d, NavigationConfig())
    p.set({"id": 1, "kind": "explore"})
    n = 0
    while not p.looked and w.t < 60:
        d.step()
        p.tick()
        n += 1
        if n % 10 == 0 and (m := w.look()) is not None:
            p.map(m)
    assert p.looked and w.t < 30 and w.x[2] < -1.5, (w.t, w.x)


def test_speeds_never_jump():
    w, p = _new()
    sent, drive = [], w.drive
    w.drive = lambda f, t, l=0.0: (sent.append((f, l, t)), drive(f, t, l))[1]
    p.set({"id": 1, "kind": "explore"})
    n = [0]

    def change(w, p):                                       # another goal every 4 s, and a stop now and then
        n[0] += 1
        if n[0] % 80 == 0:
            k = n[0] // 80
            p.set(None if k % 3 == 0 else {"id": k, "kind": "point", "point": [1.5 + k % 2, 1.5 + k % 5 / 2, 0]})
            if p.goal is None:
                for _ in range(20):
                    p.d.step()
                p.set({"id": k, "kind": "explore"})
    _run(w, p, until=100, each=change)
    assert np.abs(np.diff(np.array(sent), axis=0)).max() < 0.0501 + 1e-6 and np.abs(sent).max() > 0.3, np.abs(np.diff(np.array(sent), axis=0)).max(0)


def test_commands():
    for text, kind, what in (("Find the red mug.", "find", "red mug"), ("please go to my sofa", "find", "sofa"), ("Explore", "explore", ""),
                             ("stop!", "stop", ""), ("Where is the lamp?", "where", "lamp"), ("what's on the table", "holds", "table"),
                             ("what do you see?", "list", ""), ("sing", "unknown", "sing")):
        c = parse(text)
        assert (c.kind, c.what) == (kind, what), (text, c)
    n = lambda i, name, label, x, state="present": Node(i, name, label, center=[x, 0, 0], state=state)
    g = SceneGraph({k.id: k for k in (n(1, "white lamp", "lamp", 5), n(2, "white lamp", "lamp", 1), n(3, "blue vase", "lamp", 0),
                                      n(4, "lamp", "lamp", 0, "gone"))})
    assert [k.id for k in matching(g, "white lamp", [0, 0, 0])] == [2, 1]
    assert [k.id for k in matching(g, "lamp", [0, 0, 0])] == [2, 1, 3]              # not the one that is gone
    g.nodes[1].heard = ["old jug", "white lamp"]
    assert [k.id for k in matching(g, "jug", [0, 0, 0])] == [1]


if __name__ == "__main__":
    import sys
    for k, f in list(globals().items()):
        if k.startswith("test_") and (len(sys.argv) < 2 or sys.argv[1] in k):
            f(); print("ok", k)
