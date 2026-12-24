"""Room grid on a made-up room: a box on a floor in front of a wall, seen by a level camera."""
from types import SimpleNamespace

import numpy as np

from sgn.mapping import FREE, OCCUPIED, UNKNOWN, MappingConfig, MappingStage, RoomGrid
from sgn.mapping.room_grid import level_rotation

K = np.array([[200.0, 0, 160], [0, 200, 120], [0, 0, 1]])
POSE = np.array([[0, 0, 1.0, 0], [-1, 0, 0, 0], [0, -1, 0, 1.0], [0, 0, 0, 1]])     # at height 1 m, looking along +x
CFG = MappingConfig(device="cpu")


def _render(box_y=None, c2w=POSE):
    """Depth of floor z = 0, wall x = 4 and a 0.4 m box (x 2 to 2.4, z 0 to 0.4) centred at y = box_y; box mask."""
    v, u = np.mgrid[0:240, 0:320]
    r = np.stack([(u + 0.5 - 160) / 200, (v + 0.5 - 120) / 200, np.ones(u.shape)], -1) @ c2w[:3, :3].T
    o = c2w[:3, 3]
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


def _at(m, x, y):
    i, j = m.to_cell(np.array([x, y, 0.0]))
    return m.state[i, j], m.owner[i, j]


def test_box_wall_free_and_unknown():
    g = RoomGrid(CFG)
    d, m = _render(0.0)
    for _ in range(3):
        g.integrate(d, K, POSE, m[None], [7])
    f = g.flatten()
    assert abs(f.floor_z) < 0.051
    assert _at(f, 2.02, 0.0) == (OCCUPIED, 7)                       # the box
    assert _at(f, 4.02, 0.0)[0] == OCCUPIED or _at(f, 3.98, 0.0)[0] == OCCUPIED     # the wall
    assert _at(f, 2.02, 0.8) == (FREE, -1)                          # floor beside the box
    assert _at(f, 2.65, 0.0)[0] == UNKNOWN                          # hidden behind the box
    p = f.to_world(f.to_cell(np.array([2.02, 0.8, 0.0])))
    assert np.abs(p[:2] - [2.02, 0.8]).max() <= 0.026


def test_box_taken_away_becomes_free():
    g = RoomGrid(CFG)
    d, m = _render(0.0)
    for _ in range(10):
        g.integrate(d, K, POSE, m[None], [7])
    for _ in range(8):
        g.integrate(_render()[0], K, POSE)
    f = g.flatten()
    assert _at(f, 2.02, 0.0) == (FREE, -1)
    assert not (f.owner == 7).any()                                 # (floor cells it stood on may keep its id)


def test_tilted_world_gives_the_same_map():
    a = np.radians(9)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    up = T[:3, :3] @ [0, 0, 1.0]
    assert np.allclose(level_rotation(up) @ up, [0, 0, 1])
    d, m = _render(0.0)
    f = []
    for pose, u in ((POSE, (0, 0, 1)), (T @ POSE, up)):
        g = RoomGrid(CFG, u)
        for _ in range(3):
            g.integrate(d, K, pose, m[None], [7])
        f.append(g.flatten())
    n = [(x.state == FREE).sum() for x in f]
    assert abs(int(n[0]) - int(n[1])) < 0.05 * n[0]


def test_grid_grows_and_keeps_its_cells():
    g = RoomGrid(CFG)
    g.integrate(_render(0.0)[0], K, POSE)
    before, shape = int((g.score > 0).sum()), g.shape
    turn = POSE.copy()
    turn[:3, :3] = np.diag([-1.0, -1, 1]) @ POSE[:3, :3]            # looks along -x
    d, _ = _render()
    g.integrate(d, K, turn)
    assert (g.shape >= shape).all() and g.shape[0] > shape[0]
    assert int((g.score > 0).sum()) > before


def _mem(nodes, alias=None):
    def resolve(t):
        while t in (alias or {}):
            t = alias[t]
        return t
    return SimpleNamespace(nodes=nodes, resolve=resolve)


def _node(tid, y):
    P = np.stack(np.meshgrid([2.0, 2.2, 2.4], y + np.array([-0.2, 0, 0.2]), [0.0, 0.2, 0.4]), -1).reshape(-1, 3)
    return SimpleNamespace(tid=tid, V=P, vox=SimpleNamespace(s=0.1))


def test_moved_and_merged_objects_leave_no_ghost():
    for merged in (False, True):
        st = MappingStage(CFG)
        d, m = _render(0.0)
        old = _node(3, 0.0)
        for _ in range(4):
            st.step(d, K, POSE, m[None], [3], _mem([old]))
        assert _at(st.grid.flatten(), 2.02, 0.0) == (OCCUPIED, 3)
        if merged:                      # seen as a new track 5 at the new place, then merged into 3
            blind = np.zeros_like(d)
            new = _node(5, 0.9)
            st.step(blind, K, POSE, None, [], _mem([old, new]))
            mem = _mem([SimpleNamespace(tid=3, V=new.V, vox=new.vox)], {5: 3})
        else:
            mem = _mem([_node(3, 0.9)])
        st.step(np.zeros_like(d), K, POSE, None, [], mem)           # nothing measured: the old place is not looked at
        assert _at(st.grid.flatten(), 2.02, 0.0)[0] != OCCUPIED
        assert st.n_cleared > 0


def test_relabel():
    g = RoomGrid(CFG)
    d, m = _render(0.0)
    g.integrate(d, K, POSE, m[None], [7])
    n = int((g.owner == 7).sum())
    g.relabel({7: 2, 40: -1})
    assert n > 0 and int((g.owner == 2).sum()) == n and not (g.owner == 7).any()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
