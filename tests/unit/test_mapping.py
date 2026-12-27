"""The floor map on a made-up room: a box on a floor in front of a wall, seen by a level camera."""
from types import SimpleNamespace

import numpy as np

from sgn.mapping import FREE, LEFTOVER, OCCUPIED, UNKNOWN, WALL, MappingConfig, SceneMap, SceneMapper
from sgn.mapping.scene_map import squares
from sgn.structure import Structure
from sgn.tracking.geometry.voxels import AdaptiveVoxels

K = np.array([[400.0, 0, 320], [0, 400, 240], [0, 0, 1]])
POSE = np.array([[0, 0, 1.0, 0], [-1, 0, 0, 0], [0, -1, 0, 1.0], [0, 0, 0, 1]])     # at height 1 m, looking along +x


def _render(box_y=None, c2w=POSE):
    """Depth of floor z = 0, wall x = 4 and a 0.4 m box (x 2 to 2.4, z 0 to 0.4) centred at y = box_y; box mask."""
    v, u = np.mgrid[0:480, 0:640]
    r = np.stack([(u - 320) / 400, (v - 240) / 400, np.ones(u.shape)], -1) @ POSE[:3, :3].T
    o = POSE[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.minimum(np.where(r[..., 2] < 0, -o[2] / r[..., 2], np.inf), (4 - o[0]) / r[..., 0])
        mask = np.zeros(d.shape, bool)
        if box_y is not None:
            lo, hi = np.array([2, box_y - 0.2, 0]), np.array([2.4, box_y + 0.2, 0.4])
            a, b = (lo - o) / r, (hi - o) / r
            t0, t1 = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
            mask = (t0 < t1) & (t0 > 0) & (t0 < d)
            d = np.where(mask, t0, d)
    return d.astype(np.float32), mask


class Mem:
    """The parts of the tracker's memory the map reads."""

    def __init__(self, *nodes):
        self.nodes = list(nodes)

    def resolve(self, t):
        return t


def _node(tid, d, mask, state=1, cells=512, pose=POSE):
    """A track with the voxels one view of its mask gives."""
    v, u = np.nonzero(mask)
    z = d[v, u]
    P = np.stack([(u - 320) / 400 * z, (v - 240) / 400 * z, z], 1) @ pose[:3, :3].T + pose[:3, 3]
    vox = AdaptiveVoxels(cells, 0.01)
    vox.add(P)
    return SimpleNamespace(tid=tid, vox=vox, V=vox.means, state=state)


def _mapper(up=(0, 0, 1)):
    return SceneMapper(MappingConfig(), Structure(up=up))


def _frame(m, d, mask=None, node=None, pose=POSE):
    m.st.frame(d, K, pose, mask)
    m.step(K, pose, mask[None] if mask is not None else None, [node.tid] if mask is not None else [], Mem(*([node] if node else [])))


def _at(m, x, y):
    g = m.map().grid
    i, j = g.to_cell(np.array([x, y, 0.0]))
    if not (0 <= i < g.state.shape[0] and 0 <= j < g.state.shape[1]):
        return UNKNOWN, -1
    return g.state[i, j], g.owner[i, j]


def _wall(m):
    return OCCUPIED in (_at(m, 3.98, 0.8)[0], _at(m, 4.02, 0.8)[0])


def test_box_wall_free_and_unknown():
    m = _mapper()
    d, k = _render(0.0)
    n = _node(7, d, k)
    for _ in range(3):
        _frame(m, d, k, n)
    s = m.map()
    assert abs(s.grid.floor_z) < 0.03
    assert _at(m, 2.02, 0.0) == (OCCUPIED, 7) and _wall(m)
    assert _at(m, 2.02, 0.8) == (FREE, -1)                          # floor beside the box
    assert _at(m, 2.65, 0.0)[0] == UNKNOWN                          # hidden behind the box
    assert _at(m, 4.12, 0.8)[0] == UNKNOWN                          # behind the wall
    assert (s.owner == WALL).any() and (s.owner == LEFTOVER).sum() < 5      # everything has an owner


def test_missed_box_is_an_obstacle_until_it_is_taken_away():
    m = _mapper()
    for _ in range(4):
        _frame(m, _render(0.0)[0])
    assert _at(m, 2.02, 0.0) == (OCCUPIED, -1)
    for _ in range(6):
        _frame(m, _render()[0])
    assert _at(m, 2.02, 0.0) == (FREE, -1) and not m.left


def test_object_the_tracker_lost_stays_an_obstacle():
    m = _mapper()
    d, k = _render(0.0)
    n = _node(7, d, k)
    for _ in range(3):
        _frame(m, d, k, n)
    n.state = 2                                                     # dormant, though the box is still there
    m.step(K, POSE, None, [], Mem(n))
    assert _at(m, 2.02, 0.0) == (OCCUPIED, -1)


def test_voxels_left_at_an_old_place_are_seen_through():
    m = _mapper()
    d, k = _render(0.0)
    n = _node(7, d, k)
    _frame(m, d, k, n)
    d, k = _render(0.9)
    n.vox.add(_node(7, d, k).V)                                     # moved, but the tracker kept the old voxels too
    n.V = n.vox.means
    for _ in range(4):
        _frame(m, d, k, n)
    assert _at(m, 2.02, 0.9) == (OCCUPIED, 7) and _at(m, 2.02, 0.0) == (FREE, -1)
    d, k = _render(0.0)
    for _ in range(2):                                              # back again
        _frame(m, d, k, n)
    assert _at(m, 2.02, 0.0)[0] == OCCUPIED


def test_coarse_voxels_do_not_swell_and_leave_no_hole():
    m = _mapper()
    d, k = _render(0.0)
    n = _node(7, d, k, cells=4)
    assert n.vox.s > 0.15
    for _ in range(3):
        _frame(m, d, k, n)
    g = m.map().grid
    y = [_at(m, 2.02, v)[0] == OCCUPIED for v in np.arange(-0.175, 0.2, 0.05)]
    assert all(y)
    c = g.to_world(np.argwhere(g.state == OCCUPIED))
    c = c[c[:, 0] < 3]
    assert np.abs(c[:, 1]).max() < 0.28 and c[:, 0].min() > 1.92 and c[:, 0].max() < 2.5


def test_tilted_world_gives_the_same_map():
    a = np.radians(9)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    d, k = _render(0.0)
    n = []
    for pose, up in ((POSE, (0, 0, 1)), (T @ POSE, T[:3, :3] @ [0, 0, 1.0])):
        m = _mapper(up)
        for _ in range(3):
            _frame(m, d, k, _node(7, d, k, pose=pose), pose)
        g = m.map().grid
        n.append([(g.state == FREE).sum(), (g.owner == 7).sum()])
    assert np.abs(np.subtract(*n)).max() < 0.05 * n[0][0] and n[1][1] > 0


def test_squares_and_file():
    c, i = squares(np.array([[0.075, 0.075], [0.11, 0.0]]), np.array([0.15, 0.01]), 0.05)
    assert (i == 0).sum() == 9 and c[i == 1].tolist() == [[2, 0]]
    import tempfile
    m = _mapper()
    d, k = _render(0.0)
    _frame(m, d, k, _node(7, d, k))
    with tempfile.TemporaryDirectory() as t:
        m.save(t)
        a, b = m.map(), SceneMap.load(t + "/room_map.npz")
    assert (a.object_cells(7) == b.object_cells(7)).all() and len(b.object_cells(7)) > 10
    assert (a.blocked(3, 7) == b.blocked(3, 7)).all() and a.blocked(3, 99).sum() > a.blocked(3, 7).sum()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
