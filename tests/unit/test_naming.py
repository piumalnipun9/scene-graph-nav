"""Naming stage with a stand-in captioner (no GPU, no SmolDAM)."""
from types import SimpleNamespace

import numpy as np

from sgn.naming.config import NamingConfig
from sgn.naming.stage import NamingStage
from sgn.naming.text import clean
from sgn.naming.views import due, view_score


def test_text_kept_only_when_sure():
    assert clean('red sign "STOP"', [0.95], 0.7) == 'red sign "STOP"'
    assert clean('red sign "RutoZone"', [0.30], 0.7) == "red sign"
    assert clean('white sign "NO" and "EXIT" board', [0.9, 0.2], 0.7) == 'white sign "NO" and board'
    assert clean("red mug", [], 0.7) == "red mug"
    assert clean('red sign "STOP', [], 0.7) == "red sign"          # unfinished quote, no confidence: dropped


def test_view_score_and_rules():
    m = np.zeros((100, 100), bool); m[40:60, 40:60] = True
    edge = np.zeros((100, 100), bool); edge[40:60, 0:20] = True
    assert view_score(m) == 400 and view_score(edge) == 200 and view_score(np.zeros((9, 9), bool)) == 0
    assert due(400, None, 0, 100, 1.5, 10) and not due(50, None, 0, 100, 1.5, 10)
    named = {"view_score": 400, "frame": 5}
    assert not due(500, named, 30, 100, 1.5, 10)          # not better enough
    assert not due(900, named, 8, 100, 1.5, 10)          # too soon
    assert due(900, named, 30, 100, 1.5, 10)


class Fake:
    hints = True

    def __init__(self):
        self.calls = []

    def views(self, rgb, mask):
        return mask.sum()

    def __call__(self, views, hints):
        self.calls.append(list(zip(views, hints)))
        return [{"name": f"{h} {v}", "caption": h, "conf": 0.9} for v, h in zip(views, hints)]


def _record(frame, sizes):
    masks = np.zeros((len(sizes), 200, 200), bool)
    for k, s in enumerate(sizes):
        masks[k, 50:50 + s, 50:50 + s] = True
    return SimpleNamespace(masks=masks, rgb=np.zeros((200, 200, 3), np.uint8), frame=SimpleNamespace(index=frame))


def _mem(hits):
    return SimpleNamespace(nodes=[SimpleNamespace(tid=t, hits=h) for t, h in hits.items()], resolve=lambda t: {9: 1}.get(t, t))


def _run(background):
    cfg = NamingConfig(min_hits=2, min_view=400, rename_gain=1.5, rename_gap=10, background=background, when="live")
    fake = Fake()
    st = NamingStage(cfg, namer=fake)
    step = lambda *a: (st.step(*a), st.wait())
    step(_record(0, [30, 40]), [1, 2], _mem({1: 1, 2: 2}), ["mug", "chair"])    # track 1 has 1 hit: not yet
    step(_record(1, [30, 20]), [1, 2], _mem({1: 2, 2: 3}), ["mug", "chair"])    # 1 named; 2 too small now but was named at 0
    step(_record(2, [60, 60]), [1, 2], _mem({1: 3, 2: 4}), ["mug", "chair"])    # better view, but too soon
    step(_record(20, [60, 80]), [1, 2], _mem({1: 4, 2: 5}), ["mug", "chair"])   # renamed
    step(_record(21, [20]), [9], _mem({1: 5}), ["mug"])                         # tid 9 resolves to 1, tiny view
    return st, st.finish(lambda t: {9: 1}.get(t, t))


def test_stage_names_once_and_renames_from_a_better_view():
    for background in (False, True):
        st, names = _run(background)
        assert set(names) == {1, 2}
        assert names[2]["name"] == "chair 6400" and names[2]["frame"] == 20      # renamed from the 80 px view
        assert names[1]["name"] == "mug 3600" and names[1]["hint"] == "mug"
        assert st.n_named == 4                                                     # 2 first names + 2 renames
    assert not any(t is None for t in [v["hint"] for v in names.values()])


def test_names_at_the_end_from_the_best_view():
    fake = Fake()
    st = NamingStage(NamingConfig(min_hits=2, min_view=400, when="end"), namer=fake)
    st.step(_record(0, [30, 40, 50]), [1, 2, 9], _mem({1: 2, 2: 2}), ["mug", "chair", "mug"])
    st.step(_record(1, [35, 20]), [1, 2], _mem({1: 3, 2: 3}), ["mug", "chair"])
    assert not fake.calls and st.name(5) is None                                  # nothing named while tracking
    assert st.name(2) == "chair 1600" and len(fake.calls) == 1                    # on request, from its best view
    names = st.finish(lambda t: t)
    assert names[1]["name"] == "mug 2500" and names[1]["frame"] == 0 and names[2]["name"] == "chair 1600"
    assert len(fake.calls) == 2


def test_merged_tracks_keep_the_surer_name():
    st = NamingStage(NamingConfig(background=False), namer=Fake())
    st.names = {1: {"name": "a", "conf": 0.5}, 7: {"name": "b", "conf": 0.9}}
    assert st.finish(lambda t: 1)[1]["name"] == "b"


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
