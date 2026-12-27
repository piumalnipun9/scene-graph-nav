"""Planner on small made-up maps (5 cm cells, floor at z = 0)."""
import numpy as np

from sgn.mapping import FREE, OCCUPIED, UNKNOWN, Grid2D, SceneMap
from sgn.navigation import NavigationConfig, NoPath, Planner
from sgn.navigation.astar import astar
from sgn.navigation.plan import find_track

S = 0.05


def _room(boxes, n=100, unknown=()):
    """A 5 x 5 m room with walls; boxes: (x0, x1, y0, y1, z0, z1, track id) in cells."""
    score = np.full((n, n, 30), -4, np.int8)
    owner = np.full((n, n, 30), -1, np.int16)
    score[:, :, 0] = 10
    score[[0, -1]] = 10
    score[:, [0, -1]] = 10
    for x0, x1, y0, y1, z0, z1, t in boxes:
        score[x0:x1, y0:y1, z0:z1], owner[x0:x1, y0:y1, z0:z1] = 10, t
    st = np.where((score[:, :, 2:] > 0).any(2), OCCUPIED, FREE).astype(np.int8)
    for x0, x1, y0, y1 in unknown:
        st[x0:x1, y0:y1] = UNKNOWN
    g = Grid2D(st, owner[:, :, 2:].max(2).astype(np.int32), np.zeros(2), S, 0.025, np.eye(3))
    c = np.argwhere(score > 0)
    return SceneMap(g, (c + 0.5) * S, np.full(len(c), S), owner[tuple(c.T)].astype(int), np.array([1.0, 1.0, 0.5]))


def _clear(room, path, radius):
    """Every point of the path is further than radius (less one cell) from every obstacle cell's centre."""
    obs = (np.argwhere(room.grid.state == OCCUPIED) + 0.5) * S
    w = path.waypoints[:, :2]
    pts = np.vstack([a + (b - a) * np.linspace(0, 1, 200)[:, None] for a, b in zip(w[:-1], w[1:])])
    return np.linalg.norm(pts[:, None] - obs[None], axis=-1).min() > radius - S


def test_astar_is_as_cheap_as_dijkstra():
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    rng = np.random.default_rng(0)
    for _ in range(20):
        free, cost = rng.random((25, 25)) > 0.25, 1 + 3 * rng.random((25, 25))
        free[0, 0] = True
        goals = np.zeros_like(free)
        goals[20:, 20:] = rng.random((5, 5)) > 0.5
        rows, cols, val = [], [], []
        for x, y in np.argwhere(free):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    i, j = x + dx, y + dy
                    if (dx or dy) and 0 <= i < 25 and 0 <= j < 25 and free[i, j] and free[x, j] and free[i, y]:
                        rows.append(x * 25 + y); cols.append(i * 25 + j)
                        val.append(np.hypot(dx, dy) * 0.5 * (cost[x, y] + cost[i, j]))
        d = dijkstra(csr_matrix((val, (rows, cols)), shape=(625, 625)), indices=0)
        want = d[(goals & free).ravel()].min() if (goals & free).any() else np.inf
        p = astar(free, cost, (0, 0), goals)
        if p is None:
            assert np.isinf(want)
            continue
        got = sum(np.linalg.norm(b - a) * 0.5 * (cost[tuple(a)] + cost[tuple(b)]) for a, b in zip(p[:-1], p[1:]))
        assert abs(got - want) < 1e-6


def test_goes_round_an_obstacle_and_stops_beside_the_object():
    room = _room([(45, 50, 1, 70, 1, 28, -1), (70, 78, 20, 28, 1, 12, 7)])
    p = Planner(room).to_object([1.0, 1.0, 0.5], 7)
    assert p.visible and p.unseen_start_m == 0
    assert 0.3 < p.target_m <= 0.3 + 0.15 + 2 * S
    assert p.length_m > 4 and _clear(room, p, 0.3)
    end, box = p.waypoints[-1, :2], np.array([74, 24]) * S
    assert abs(p.yaw - np.arctan2(*(box - end)[::-1])) < 0.6


def test_object_on_a_table_and_behind_a_wall():
    # a mug (5) on a table against a thin wall: from the far side of the wall it is nearer, but the wall is in the way
    room = _room([(1, 70, 50, 52, 1, 28, -1), (20, 40, 30, 50, 12, 14, 2), (28, 31, 47, 50, 14, 17, 5)])
    p = Planner(room).to_object([4.5, 4.5, 0.5], 5)
    assert p.visible and p.waypoints[-1, 1] < 50 * S


def test_closed_off_and_unknown():
    room = _room([(1, 99, 50, 52, 1, 28, -1), (20, 28, 80, 88, 1, 12, 7)])
    pl = Planner(room)
    for f in (lambda: pl.to_object([1.0, 1.0, 0], 7), lambda: pl.to_object([1.0, 1.0, 0], 99)):
        try:
            f()
        except NoPath:
            continue
        raise AssertionError("expected NoPath")
    room = _room([(82, 90, 20, 28, 1, 12, 7)], unknown=[(45, 50, 1, 99)])
    try:
        Planner(room).to_object([1.0, 1.0, 0], 7)
        raise AssertionError("went through unknown cells")
    except NoPath:
        pass
    assert Planner(room, NavigationConfig(through_unknown=True)).to_object([1.0, 1.0, 0], 7).visible


def test_starts_from_unseen_floor():
    room = _room([(70, 78, 20, 28, 1, 12, 7)], unknown=[(15, 25, 15, 25)])
    p = Planner(room).to_object([1.0, 1.0, 0.5], 7)
    assert 0 < p.unseen_start_m < 0.5 and np.allclose(p.waypoints[0], [1.0, 1.0, 0.025])


def test_map_file_round_trip(tmp=None):
    import tempfile
    room = _room([(70, 78, 20, 28, 1, 12, 7)])
    with tempfile.TemporaryDirectory() as d:
        room.save(d + "/m.npz")
        b = SceneMap.load(d + "/m.npz")
    a, b = (Planner(r).to_object(r.camera, 7) for r in (room, b))
    assert np.allclose(a.waypoints, b.waypoints)


def test_find_track_by_name():
    names = {1: "red mug", 2: "white mug", 3: "mug"}
    assert find_track("12", names) == 12 and find_track("Red mug", names) == 1 and find_track("mug", names) == 3
    try:
        find_track("lamp", names)
        raise AssertionError
    except SystemExit:
        pass


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
