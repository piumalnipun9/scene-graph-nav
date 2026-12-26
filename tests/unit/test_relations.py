"""Relations (sgn.relations): 3D cues, floor / wall regions, regions, edges. No GPU, no weights."""
import numpy as np

from sgn.relations.geometry3d import K, all_pairs
from sgn.relations.graph import edges, pooled, ranked
from sgn.relations.regions import MAX_BOXES, from_id_image, select
from sgn.structure import CEILING, FLOOR, WALL0, Structure
from sgn.structure.points import VoxelPoints
from sgn.relations.vocab import PHRASES

def box(lo, hi, n=2000, seed=0):
    """Points on the surface of an axis-aligned box."""
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    p = lo + rng.random((n, 3)) * (hi - lo)
    ax = rng.integers(0, 3, n)
    side = rng.random(n) < 0.5
    p[np.arange(n), ax] = np.where(side, lo[ax], hi[ax])
    return p


def test_cup_on_table():
    table = box([0, 0, 0.70], [1.0, 0.6, 0.75], seed=1)           # table top
    cup = box([0.4, 0.2, 0.75], [0.5, 0.3, 0.85], seed=2)          # resting on it
    ids, f = all_pairs({1: cup, 2: table})
    assert f.shape == (2, 2, K)
    cup_on_table = f[list(ids).index(1), list(ids).index(2)]
    assert abs(cup_on_table[0]) < 0.02                              # gap: cup bottom at table top
    assert cup_on_table[3] > 0.9                                    # cup footprint inside the table's
    assert cup_on_table[8] > 0.5                                    # contact at the cup's bottom
    assert cup_on_table[14] > 0.7                                   # cup base above the floor
    table_under_cup = f[list(ids).index(2), list(ids).index(1)]
    assert table_under_cup[0] < -0.05                               # the reverse pair is not "on"


def test_picture_on_wall():
    wall = box([0, 0, 0], [0.02, 3.0, 2.6], seed=3)
    picture = box([0.02, 1.0, 1.2], [0.05, 1.6, 1.7], seed=4)
    ids, f = all_pairs({1: picture, 2: wall})
    pw = f[list(ids).index(1), list(ids).index(2)]
    assert pw[6] < 0.03                                             # touching
    assert pw[16] < 0.2                                             # the object is vertical (nz_o ~ 0)
    assert pw[14] > 1.0                                             # well above the floor


def test_far_apart():
    a, b = box([0, 0, 0], [0.5, 0.5, 0.5], seed=5), box([3, 3, 0], [3.5, 3.5, 0.5], seed=6)
    ids, f = all_pairs({1: a, 2: b})
    ab = f[0, 1]
    assert ab[6] > 3.0 and ab[7] == 0.0 and ab[3] == 0.0
    assert abs(ab[10] - np.hypot(3, 3)) < 0.1


def test_skips_tiny_objects():
    ids, f = all_pairs({1: box([0, 0, 0], [1, 1, 1]), 2: np.zeros((3, 3))})
    assert list(ids) == [1] and f.shape == (1, 1, K)


def render_room(W=160, H=120, f=80.0):
    """Depth of a camera at (0, 0, 1.2) looking along +x (level) in a room: floor z=0, ceiling z=2.5, wall x=3."""
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    c2w = np.eye(4)
    c2w[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)     # cam z -> world +x, cam y -> world -z
    c2w[:3, 3] = [0, 0, 1.2]
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    rays = np.stack([(u - K[0, 2]) / f, (v - K[1, 2]) / f, np.ones_like(u)], -1) @ c2w[:3, :3].T
    t = np.full(u.shape, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        for tt in [(3.0 - 0) / rays[..., 0], (0 - 1.2) / rays[..., 2], (2.5 - 1.2) / rays[..., 2]]:
            t = np.where((tt > 0) & (tt < t), tt, t)
    depth = (t * (rays @ c2w[:3, :3][:, 2])).astype(np.float32)               # planar z-depth
    return depth, K, c2w


def test_floor_ceiling_wall():
    depth, K, c2w = render_room()
    st = Structure()
    regions = st.frame(depth, K, c2w)
    assert abs(st.floor_z - 0.0) < 0.02 and abs(st.ceil_z - 2.5) < 0.02
    assert FLOOR in regions and CEILING in regions and WALL0 in regions
    assert abs(np.median(st.points(WALL0)[:, 0]) - 3.0) < 0.02
    assert len(st.walls) == 1 and np.allclose(st.walls[WALL0].n, [-1, 0, 0], atol=1e-3)     # facing the camera


def test_voxel_points_dedupe():
    vp = VoxelPoints(cell=0.1)
    vp.add(1, np.array([[0.01, 0.01, 0.01], [0.02, 0.02, 0.02], [0.5, 0.5, 0.5]]))
    vp.add(1, np.array([[0.03, 0.03, 0.03]]))
    assert len(vp[1]) == 2


def test_order_and_boxes():
    ids = np.zeros((100, 200), np.uint16)
    ids[10:20, 30:40] = 5          # 100 px
    ids[50:90, 100:180] = 7        # 3200 px
    ids[0, 0] = 9                  # 1 px: below 0.2 % of the image, dropped
    k, masks, boxes = from_id_image(ids)
    assert list(k) == [7, 5]
    assert boxes[0].tolist() == [100, 50, 180, 90]
    assert boxes[1].tolist() == [30, 10, 40, 20]
    assert masks[0].sum() == 3200


def test_at_most_max_boxes():
    masks = [np.ones((50, 50), bool)] * (MAX_BOXES + 5)
    k, kept, boxes = select(np.arange(len(masks)), masks)
    assert len(k) == MAX_BOXES and boxes.shape == (MAX_BOXES, 4)


def test_empty():
    k, kept, boxes = select(np.zeros(0, int), [])
    assert len(k) == 0 and boxes.shape == (0, 4)


V = PHRASES
COL = {p: i for i, p in enumerate(V)}


def frame_scores(pairs):
    """[(s, o, {phrase: score})] -> sub, obj, scores [n, |V|]."""
    sub, obj, sc = [], [], []
    for s, o, d in pairs:
        row = np.zeros(len(V), np.float32)
        for p, v in d.items():
            row[COL[p]] = v
        sub.append(s); obj.append(o); sc.append(row)
    return np.array(sub), np.array(obj), np.stack(sc)


def test_pooling_averages_frames_and_takes_group_max():
    sub, obj, sc = frame_scores([(1, 2, {"standing on": 0.9, "lying on": 0.2}),
                                 (1, 2, {"lying on": 0.5})])
    p = pooled(sub, obj, sc, V)
    assert abs(p[(1, 2)]["on"] - 0.7) < 1e-6          # mean of 0.9 and 0.5 (group max per frame)


def test_one_parent_per_subject_and_symmetric_near():
    sub, obj, sc = frame_scores([(1, 2, {"standing on": 0.9}), (1, 3, {"standing on": 0.8}),
                                 (4, 5, {"close by": 0.3}), (5, 4, {"close by": 0.95}),
                                 (6, 7, {"attached to": 0.97})])
    e = edges(pooled(sub, obj, sc, V), {"on": 0.5, "near": 0.9, "mounted_on": 0.96, "in": 0.99})
    assert e == {(1, "on", 2), (4, "near", 5), (6, "mounted_on", 7)}


def test_ranked_near_is_undirected():
    sub, obj, sc = frame_scores([(4, 5, {"close by": 0.3}), (5, 4, {"close by": 0.6})])
    r = ranked(pooled(sub, obj, sc, V), "near")
    assert len(r) == 1 and abs(r[0][0] - 0.6) < 1e-6 and r[0][1:] == (4, 5)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
