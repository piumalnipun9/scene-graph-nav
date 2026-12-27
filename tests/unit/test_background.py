"""Names and relations beside tracking (sgn/scene_graph/background.py): what is asked for and when. No process, no models."""
from types import SimpleNamespace

import numpy as np

from sgn.naming.config import NamingConfig
from sgn.relations.scores import PairScores
from sgn.relations.stage import RelationsConfig
from sgn.relations.vocab import PHRASES
from sgn.scene_graph.background import CONFIRMED, Background, _unpack
from sgn.structure.snapshot import Surfaces


class Bg(Background):
    """Messages are kept in lists, answers are given by hand."""
    def __init__(self, **kw):
        super().__init__(NamingConfig(min_view=400, rename_gap=5), RelationsConfig(), start=False, **kw)
        self.sent, self.back = [], []

    def _ask(self, what, x):
        self.sent.append((what, x))

    def _poll(self):
        return bool(self.back)

    def _receive(self, mem):
        self._take(*self.back.pop(0), mem)

    def answer(self, what):
        x = next(x for w, x in self.sent if w == what)
        self.sent.remove(next(m for m in self.sent if m[0] == what))
        if what == "names":
            self.back.append((what, ([j[0] for j in x], [{"name": f"thing {j[0]}", "caption": "", "conf": 0.9} for j in x], 1.0)))
        else:
            self.back.append((what, (x[0], np.array([1]), np.array([2]), np.ones((1, len(PHRASES)), np.float16),
                                     Surfaces(x[0], 0.0, {}, {}), 1.0)))


def world(state=CONFIRMED, alias=None):
    nodes = [SimpleNamespace(tid=t, state=state, vox=object(), V=np.zeros((20, 3))) for t in (1, 2)]
    alias = alias or {}
    return SimpleNamespace(nodes=nodes, alias=alias, resolve=lambda t: alias.get(t, t))


def record(fi, size=30):
    m = np.zeros((2, 101, 99), bool)                # not a multiple of 8 pixels
    m[0, 10:10 + size, 10:10 + size] = m[1, 50:80, 50:80] = True
    f = SimpleNamespace(index=fi, K=np.eye(3), c2w=np.eye(4))
    return SimpleNamespace(masks=m, rgb=np.zeros((101, 99, 3), np.uint8), depth=np.ones((101, 99)), frame=f)


def test_nothing_before_a_track_is_confirmed():
    bg = Bg()
    assert not bg.step(record(0), [1, 2], world(state=0)) and not bg.sent


def test_new_and_moved_tracks_are_scored_and_the_rest_every_refresh():
    bg, mem = Bg(refresh_s=1e9), world()
    assert bg.step(record(0), [1, 2], mem)
    assert not bg.step(record(1), [1, 2], mem)                          # nothing new
    mem.nodes[0].vox = object()                                         # moved: its shape started afresh
    assert bg.step(record(2), [1, 2], mem)
    x = [x for w, x in bg.sent if w == "relations"]
    assert [j[0] for j in x] == [0, 2] and x[0][1] == [1, 2] and (_unpack(x[0][2], x[0][3]) == record(0).masks).all()
    bg.answer("relations"), bg.answer("relations")
    bg.refresh_s = 0
    assert bg.step(record(3), [1, 2], mem)                              # both answers taken, due again
    assert bg.relations.frames == [0, 2] and bg.open == 1
    assert not bg.step(record(4), [1, 2], mem)                          # busy: a refresh does not queue up
    e = bg.relations.edges(mem.resolve, span={1: (1, 99), 2: (0, 99)})
    assert {(x["subject"], x["object"]) for x in e} == {(1, 2)}
    assert bg.relations.edges(mem.resolve, span={1: (3, 99), 2: (0, 99)}) == []      # not seen since it moved


def test_a_slow_process_is_not_flooded():
    bg, mem = Bg(), world()
    for f in range(10):
        mem.nodes[0].vox = object()
        bg.step(record(f), [1, 2], mem)
    assert sum(w == "relations" for w, _ in bg.sent) == 3 and sum(w == "names" for w, _ in bg.sent) == 1


def test_named_once_then_from_a_much_better_view():
    bg, mem = Bg(), world()
    bg.step(record(0), [1, 2], mem, ["mug", "chair"])
    assert [j[0] for j in bg.sent[0][1]] == [1, 2] and bg.sent[0][1][0][3] == "mug"
    bg.answer("names")
    bg.step(record(1, 32), [1, 2], mem)                                 # little better
    assert bg.names[1]["name"] == "thing 1" and not any(w == "names" for w, _ in bg.sent)
    bg.step(record(2, 40), [1, 2], mem)                                 # better, too soon
    assert not any(w == "names" for w, _ in bg.sent)
    bg.step(record(6), [1, 2], mem)                                     # its best view is asked about now
    x = next(x for w, x in bg.sent if w == "names")
    assert [j[0] for j in x] == [1] and np.unpackbits(x[0][2]).sum() == 1600


def test_merged_while_being_named():
    bg, mem = Bg(), world()
    bg.step(record(0), [1, 2], mem)
    bg.answer("names")
    mem.alias[2] = 1
    mem.nodes.pop()
    bg.step(record(1), [1, 2], mem)
    assert set(bg.names) == {1}


def test_scores_without_a_model():
    s = PairScores(structure=Surfaces(0, 0.0, {1_000_005: 1_000_002}, {}))
    s.add([], [], [])
    s.add(np.array([1]), np.array([1_000_005]), np.ones((1, len(PHRASES))))
    assert s.fi == 2 and s.records["frame"][0].tolist() == [1]
    assert (1, "on", 1_000_002) in s.graph()                            # the wall's id after joining


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
