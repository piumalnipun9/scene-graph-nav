"""The scene graph on a made-up tracker memory and made-up relation scores: a book carried from a cabinet to a desk."""
import numpy as np

from sgn.core.structures import Detection
from sgn.relations.graph import RELS, edges, pooled
from sgn.relations.stage import RelationStage
from sgn.relations.vocab import GROUPS
from sgn.scene_graph import SceneGraph, SceneGraphStage
from sgn.scene_graph.draw import draw
from sgn.tracking.config import LifecycleConfig, ShapeConfig
from sgn.tracking.memory import DORMANT, Memory

FLOOR = 1_000_000
VOCAB = [sorted(GROUPS[r])[0] for r in RELS]


class Rel(RelationStage):
    """The stage without its model: scores are put in by hand."""
    class R:
        thresholds = {r: 0.5 for r in RELS}

        def __init__(self):
            self.rows = []

        def pooled(self, resolve=None, keep=None):
            f, s, o, r, p = (np.array([x[k] for x in self.rows]) for k in range(5))
            s, o = (np.array([i if i >= FLOOR else resolve(int(i)) for i in v]) for v in (s, o))
            sc = p[:, None] * (np.arange(len(RELS))[None] == r[:, None])
            k = np.ones(len(f), bool) if keep is None else keep(f, s, o)
            return pooled(s[k], o[k], sc[k], VOCAB) if k.any() else {}

        def graph(self, resolve=None, keep=None):
            return edges(self.pooled(resolve, keep), self.thresholds)

        def name(self, i, labels=None):
            return str(i)

    def __init__(self):
        self.rel, self.frames = Rel.R(), list(range(100))
        self.cfg = type("C", (), {"min_hits": 2})

    floor_z = 0.1

    def see(self, f, s, rel, o, p=0.9):
        self.rel.rows.append((f, s, o, RELS.index(rel), p))


def det(c, size=(0.3, 0.2, 0.1)):
    P = np.random.default_rng(0).uniform(-0.5, 0.5, (256, 3)) * size + c
    return Detection(np.array([1.0, 0]), None, P.mean(0), np.array(size), P, np.zeros(1, np.uint8), np.zeros(4), 0)


def world():
    np.random.seed(0)
    return Memory(ShapeConfig(), LifecycleConfig()), SceneGraphStage(), Rel()


CAB, DESK = (0, 0, 0.5), (3, 0, 0.4)
BIG = (1.0, 0.5, 0.8)


def see_all(mem, st, rel, frames, nodes, book_on):
    for f in frames:
        for n, c, size in nodes:
            mem.update(n, det(c, size), f)
        st.step(f, mem)
        rel.see(f, 0, "on", FLOOR), rel.see(f, 1, "on", FLOOR)
        rel.see(f, nodes[-1][0].tid, "on", book_on)


def start():
    mem, st, rel = world()
    cab, desk, book = mem.new(det(CAB, BIG), 0), mem.new(det(DESK, BIG), 0), mem.new(det((0, 0, 0.95)), 0)
    st.step(0, mem)
    see_all(mem, st, rel, range(1, 20), [(cab, CAB, BIG), (desk, DESK, BIG), (book, (0, 0, 0.95), (0.3, 0.2, 0.1))], 0)
    return mem, st, rel, cab, desk, book


def on(g, i):
    e = g.support(i)
    return e and (e.relation, e.object)


def test_moved_while_seen():
    mem, st, rel, cab, desk, book = start()
    see_all(mem, st, rel, range(20, 24), [(cab, CAB, BIG), (desk, DESK, BIG), (book, (3, 0, 0.85), (0.3, 0.2, 0.1))], 1)
    g = st.graph(mem, rel, {2: "green book"})
    assert on(g, 2) == ("on", 1), g.edges               # 19 frames on the cabinet, 4 on the desk
    assert on(g, 0) == ("on", FLOOR) and g.nodes[2].moves == 1 and g.nodes[0].moves == 0
    m = [x for x in g.log if x["event"] == "moved"]
    assert len(m) == 1 and m[0]["frame"] == 20 and m[0]["from"]["object"] == 0 and m[0]["to"]["object"] == 1
    assert [n.id for n in g.find("green book")] == [2] and [n.id for n in g.holds(1)] == [2] and g.holds(0) == []
    assert g.where(2).startswith("on object 1, on floor") and "moved 3.0 m, on object 0 -> on object 1" in g.text()


def test_found_again_as_a_new_track():
    """Moved out of view: the old track goes dormant, a new one is born and merged into it."""
    mem, st, rel, cab, desk, book = start()
    book.state = DORMANT
    mem.events.append((30, 2, "dormant"))
    st.step(30, mem)
    g = st.graph(mem, rel)
    assert g.nodes[2].state == "gone" and g.support(2) is None and "was on object 0" in g.where(2)
    new = mem.new(det((3, 0, 0.85)), 40)
    st.step(40, mem)
    see_all(mem, st, rel, range(41, 45), [(cab, CAB, BIG), (desk, DESK, BIG), (new, (3, 0, 0.85), (0.3, 0.2, 0.1))], 1)
    mem.merge(book, new, 45)
    st.step(45, mem)
    g = st.graph(mem, rel, frames=[10 * i for i in range(100)])
    assert 3 not in g.nodes and g.nodes[2].state == "present" and on(g, 2) == ("on", 1)
    assert [(x["frame"], x["event"]) for x in g.log if x["id"] == 2] == [(0, "seen"), (300, "gone"), (400, "moved")]
    assert g.log[-1]["from"]["object"] == 0 and g.log[-1]["to"]["object"] == 1


def test_duplicate_merged_in_place_is_no_move():
    mem, st, rel, cab, desk, book = start()
    twin = mem.new(det((0.03, 0, 0.95)), 20)
    st.step(20, mem)
    mem.merge(book, twin, 21)
    st.step(21, mem)
    g = st.graph(mem, rel)
    assert g.nodes[2].moves == 0 and on(g, 2) == ("on", 0) and not [x for x in g.log if x["event"] == "moved"]


def test_one_support_and_no_circles():
    mem, st, rel = world()
    for c, size in ((CAB, BIG), (DESK, BIG), ((0, 0, 0.95), (0.3, 0.2, 0.1))):
        n = mem.new(det(c, size), 0)
        mem.update(n, det(c, size), 1)
    st.step(1, mem)
    for f in range(1, 20):
        rel.see(f, 1, "on", FLOOR)
        rel.see(f, 0, "near", 1)
        rel.see(f, 2, "in", 0, 1.8), rel.see(f, 2, "on", 0, 1.9)    # on and in the cabinet (halved: two rows a pair)
        rel.see(f, 0, "in", 2, 0.6)                                 # and, less surely, the cabinet in the book
    g = st.graph(mem, rel)
    assert sum(e.subject == 2 and e.relation != "near" for e in g.edges) == 1
    assert on(g, 2) == ("on", 0) and (on(g, 0) or (0, FLOOR))[1] == FLOOR
    assert [n.id for n in g.near(1)] == [0]


def test_geometry_where_the_model_is_silent():
    mem, st, rel = world()
    for c, size in (((0, 0, 0.5), BIG), ((0.1, 0, 0.955), (0.3, 0.2, 0.1)), ((0, 0, 1.6), (0.3, 0.2, 0.1))):
        n = mem.new(det(c, size), 0)
        mem.update(n, det(c, size), 1)
    st.step(1, mem)
    rel.see(1, 0, "near", 1)
    g = st.graph(mem, rel)
    assert on(g, 0) == ("on", FLOOR) and on(g, 1) == ("on", 0) and on(g, 2) is None      # the third hangs in the air
    assert g.support(1).by == "geometry" and "on object 0, on floor" == g.where(1)


def test_file_text_picture_and_no_relations(tmp=None):
    import tempfile
    mem, st, rel, *_ = start()
    g = st.graph(mem, rel, {0: "white cabinet"}, {0: "cabinet"})
    with tempfile.TemporaryDirectory() as d:
        g.save(d + "/g.json")
        h = SceneGraph.load(d + "/g.json")
    assert h.to_dict() == g.to_dict() and "on: white cabinet [0]" in h.text()
    assert draw(g).size[0] == 1100
    g = st.graph(mem)
    assert len(g.nodes) == 3 and not g.edges and g.where(0) == "place unknown" and draw(SceneGraph()).size[0] == 1100


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
