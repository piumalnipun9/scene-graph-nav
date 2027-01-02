"""Tracking unit tests (no data, no GPU):  python -m pytest tests/unit  or  python -m tests.unit.test_tracking"""
import numpy as np

from sgn.tracking.association.scoring import assign
from eval.metrics.tracking import evaluate, idf1
from sgn.tracking.geometry import shape


def test_assign_prefers_match_over_new():
    S = np.array([[0.9, 0.1], [0.2, 0.25]])
    a = assign(S, new_threshold=0.3)
    assert a[0] == 0                # strong match
    assert a[1] == -1               # every score below the new-object threshold -> new


def test_assign_one_node_per_detection():
    S = np.array([[0.9], [0.8]])
    a = assign(S, 0.3)
    assert sorted(a.tolist()) == [-1, 0]


def test_fit_zero_for_same_shape():
    rng = np.random.default_rng(0)
    V = rng.uniform(-0.2, 0.2, (200, 3)).astype(np.float32)
    sp = shape.spacing(V)
    assert shape.fit(V, V, sp) < 1e-6
    assert shape.fit(V + 2.0, V, sp) > 1.0       # far apart


def test_align_undoes_a_shift():
    rng = np.random.default_rng(1)
    V = rng.uniform(-0.3, 0.3, (300, 3)).astype(np.float32)
    sp = shape.spacing(V)
    P = V[:64] + np.array([1.5, -0.7, 0.0], np.float32)          # moved object
    assert shape.align(P, V, sp) < shape.fit(P, V, sp)
    assert shape.align(P, V, sp) < 1.0


def test_idf1_and_switches():
    gt = np.array([1, 1, 1, 2, 2, 2])
    df = np.array([0, 1, 2, 0, 1, 2])
    assert idf1(gt, np.array([5, 5, 5, 6, 6, 6])) == 1.0
    r = evaluate(gt, df, np.arange(3), np.array([5, 7, 7, 6, 6, 6]))
    assert r["id_switches"] == 1 and r["n_tracks"] == 3


def _node(tid, V, view, born, last, state, sp=0.02):
    from sgn.tracking.memory import Node
    ext = np.ptp(V, 0)
    return Node(tid, [view], [], V.mean(0), ext, None, V, sp, None, None, last, born, hits=9, state=state,
                seen=[born, last], views=view[None])


def _box(rng, size, n=300):
    P = rng.uniform(-0.5, 0.5, (n, 3))
    side = rng.integers(0, 3, n)
    P[np.arange(n), side] = np.sign(P[np.arange(n), side]) * 0.5
    return (P * size).astype(np.float32)


def test_two_way_shape_distance():
    from sgn.tracking.geometry.overlap import two_way
    V = _box(np.random.default_rng(2), [0.6, 0.3, 0.8])
    R = shape._rotz(np.pi / 3)
    half = (V @ R.T + 2.0)[V[:, 0] > -0.1]                         # turned, moved, one side not seen
    cup = _box(np.random.default_rng(3), [0.1, 0.1, 0.1])          # lies on the box's surface, but is not the box
    same, other = two_way([V, V], [half, cup], np.array([0.03, 0.03]))
    assert same < 2.0 < 5.0 < other


def test_views_keep_different_sides():
    from sgn.tracking.memory import add_view
    e = np.eye(6, dtype=np.float32)
    v = None
    for t in (e[0], e[0], e[1], e[2]):
        v = add_view(v, t, 3, 0.95)
    assert len(v) == 3                                             # the repeated view is not added
    near = (e[0] + 0.5 * e[1]) / np.linalg.norm(e[0] + 0.5 * e[1])
    v = add_view(v, near, 3, 0.95)
    assert len(v) == 3 and (v @ e[2]).max() == 1.0                 # one of the alike makes room, not the odd one


def test_rematch_merges_a_clear_winner_only():
    from sgn.tracking.config import TrackerConfig
    from sgn.tracking.memory import CONFIRMED, DORMANT, Memory
    from sgn.tracking.rematch import Rematcher
    V = _box(np.random.default_rng(4), [0.5, 0.3, 0.7])
    look = np.eye(4, dtype=np.float32)[0]
    cfg = TrackerConfig()

    def run(old_states, last_present=-1):
        mem = Memory(cfg.shape, cfg.life)
        mem.nodes = [_node(i, V, look, 0, 5, s) for i, s in enumerate(old_states)]
        mem.nodes[0].last_present = last_present
        mem.nodes.append(_node(9, V + 3.0, look, 10, 20, CONFIRMED))
        Rematcher(cfg.rematch).step(mem, 20)
        return mem.resolve(9)
    assert run([DORMANT]) == 0                                     # its old place is empty: the same object
    assert run([CONFIRMED]) == 9                                   # nobody looked at the old place
    assert run([DORMANT, DORMANT]) == 9                            # two look-alikes: no clear winner
    assert run([DORMANT], last_present=12) == 9                    # still seen there after the new one appeared


def _seen(tid, V, view, hits, last=20):
    n = _node(tid, V, view, 0, last, 1)
    from sgn.tracking.geometry.voxels import AdaptiveVoxels
    n.hits, n.vox = hits, AdaptiveVoxels(512, 0.01)
    n.vox.add(V)
    return n


def test_a_piece_joins_its_whole_but_a_neighbour_does_not():
    from sgn.tracking.config import LifecycleConfig, PartsConfig, ShapeConfig
    from sgn.tracking.memory import Memory
    from sgn.tracking.parts import Parts
    rng = np.random.default_rng(0)
    couch = _box(rng, [2.0, 0.8, 0.8], 500)
    end = couch[couch[:, 0] > np.percentile(couch[:, 0], 75)]
    a, b = np.eye(8)[0], np.array([0.8, 0.6, 0, 0, 0, 0, 0, 0])
    for inside, left in ((4, 1), (1, 2)):                       # of 5 frames that show both: a piece; a thing standing there
        mem, parts = Memory(ShapeConfig(), LifecycleConfig()), Parts(PartsConfig())
        mem.nodes = [_seen(0, couch, a, 30), _seen(1, end, b, 5)]
        parts.inside[1, 0], parts.together[0, 1] = inside, 5
        parts.step(mem, 20)
        assert len(mem.nodes) == left, (inside, [n.tid for n in mem.nodes])
    assert mem.resolve(1) == 1
    mem.absorb(mem.nodes[0], mem.nodes[1], 20)
    assert mem.resolve(1) == 0 and mem.nodes[0].hits == 35 and (mem.nodes[0].parts @ b).max() > 0.99


def test_a_stray_outline_on_an_object_is_held_back():
    from sgn.tracking.config import PartsConfig, TrackerConfig
    from sgn.tracking.parts import Parts
    from sgn.tracking.tracker import Tracker
    rng = np.random.default_rng(0)
    couch = _box(rng, [2.0, 0.8, 0.8], 500)
    end = couch[couch[:, 0] > np.percentile(couch[:, 0], 75)]
    a, like, other = np.eye(8)[0], np.array([0.8, 0.6, 0, 0, 0, 0, 0, 0]), np.eye(8)[1]
    trk = Tracker(TrackerConfig(device="cpu"))
    trk.mem.nodes = [_seen(0, couch, a, 30), _seen(1, end, other, 3), _seen(2, end, other, 9), _seen(3, end + 5.0, other, 3),
                     _seen(4, couch[np.linalg.norm(couch - couch[0], axis=1) < 0.15], other, 3)]
    assert trk.mem.held() == {1}                                # seen often, alone somewhere, or small (a book on it): shown
    trk.parts.inside[4, 0] = 1
    assert trk.mem.held() == {1, 4}                             # small, but it lay inside the couch's mask
    parts, mem = Parts(PartsConfig()), trk.mem
    mem.nodes = [_seen(0, couch, a, 30), _seen(1, end, like, 3)]
    parts.step(mem, 21)
    assert len(mem.nodes) == 2                                  # not its turn
    parts.step(mem, 21, now=True)
    assert mem.resolve(1) == 0                                  # never in one image, alike, all of it on the couch: a fragment


def test_one_detection_per_track():
    from sgn.core.structures import one_per_track
    m = np.zeros((3, 4, 4), bool)
    m[0, :1], m[1, :3], m[2, :2] = True, True, True
    assert one_per_track([7, 7, 5], m) == [1, 2] and one_per_track([1, 2, 3], m) == [0, 1, 2]


def test_an_object_outlined_twice_keeps_the_surer_mask():
    import torch
    from sgn.perception.segmentation.yoloe import YOLOESegmenter
    s = object.__new__(YOLOESegmenter)
    s.max_share, s.same_iou, s.part, s.min_px, s.inside = 1.0, 0.6, 0.8, 10, []
    m = torch.zeros((3, 64, 64), dtype=torch.bool)
    m[0, 8:56, 8:56], m[1, 8:56, 12:56], m[2, 16:28, 16:28] = True, True, True      # twice the same, and a piece
    ms, _, labels = s.clean(m, ["couch", "sofa", "pillow"], np.array([0.5, 0.9, 0.4]))
    assert labels == ["sofa", "pillow"] and s.inside == [(1, 0)] and not (ms[0] & ms[1]).any()


def test_tracking_yaml_matches_defaults():
    from sgn.tracking.config import TrackerConfig, load_config
    assert load_config("configs/tracking.yaml") == TrackerConfig()


if __name__ == "__main__":          # without pytest
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)

