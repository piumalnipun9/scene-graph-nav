"""Room boundary (sgn.structure): planes at any angle, openings, separate walls, cabinets, joined pieces, exports."""
import json
import tempfile
from pathlib import Path

import numpy as np

from sgn.structure import FLOOR, WALL0, Structure

K = np.array([[160.0, 0, 160], [0, 160.0, 120], [0, 0, 1]])


def camera(pos, yaw):
    """Level camera at pos looking along yaw (radians, from +x)."""
    f, T = np.array([np.cos(yaw), np.sin(yaw), 0]), np.eye(4)
    T[:3, :3] = np.stack([[f[1], -f[0], 0], [0, 0, -1], f], 1)
    T[:3, 3] = pos
    return T


def render(T, quads, H=240, W=320):
    """Depth of rectangles (corner, edge a, edge b) seen by the camera; exact."""
    u, v = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0)
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ T[:3, :3].T
    best = np.full(u.shape, np.inf)
    for o, a, b in quads:
        o, a, b = (np.asarray(x, float) for x in (o, a, b))
        n = np.cross(a, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((o - T[:3, 3]) @ n) / (ray @ n)
            q = T[:3, 3] + ray * t[..., None] - o
            i, j = q @ a / (a @ a), q @ b / (b @ b)
            best = np.where((t > 0.01) & (t < best) & (i >= 0) & (i <= 1) & (j >= 0) & (j <= 1), t, best)
    return np.where(np.isfinite(best), best, 0).astype(np.float32)


FLOOR_Q = ([-10, -10, 0], [20, 0, 0], [0, 20, 0])
CEIL_Q = ([-10, -10, 2.5], [20, 0, 0], [0, 20, 0])


def run(quads, cams, **kw):
    st = Structure(**kw)
    for T in cams:
        st.frame(render(T, quads), K, T)
    return st


def walls(st):
    return [s for s in st.surfaces.values() if s.kind == "wall"]


def test_diagonal_wall():
    quads = [FLOOR_Q, CEIL_Q, ([3, -3, 0], [-3, 6, 0], [0, 0, 2.5])]         # at 63 degrees to the axes
    st = run(quads, [camera([-3, -1.5, 1.2], a) for a in (0.3, 0.46, 0.6)])
    w, = walls(st)
    n = np.array([6, 3, 0]) / np.hypot(6, 3)
    assert abs(abs(w.n @ n) - 1) < 1e-4 and abs(abs(w.d) - abs(np.array([3, -3, 0]) @ n)) < 0.02
    assert abs(st.floor_z) < 0.01 and FLOOR in st.regions


def test_door_is_an_opening_and_hidden_is_not():
    # wall x = 3 with a doorway y in [0, 1] up to 2 m, another wall behind; a box hides part of the wall at y in [-1.6, -1]
    quads = [FLOOR_Q, CEIL_Q, ([3, -3, 0], [0, 3, 0], [0, 0, 2.5]), ([3, 1, 0], [0, 2, 0], [0, 0, 2.5]),
             ([3, 0, 2], [0, 1, 0], [0, 0, 0.5]), ([6, -8, 0], [0, 16, 0], [0, 0, 2.5]), ([1.5, -0.8, 0], [0, 0.3, 0], [0, 0, 1.0])]
    st = run(quads, [camera([0, 0.2, 1.2], a) for a in (0, 0.2, -0.2, 0.1)])
    w = next(w for w in walls(st) if abs(abs(w.d) - 3) < 0.05)
    doors = [o for o in w.openings(st.floor_z) if o["kind"] == "door"]
    assert len(doors) == 1
    y = np.sort(w.point(np.array(doors[0]["uv"]))[:, 1])
    assert abs(y[0]) < 0.11 and abs(y[1] - 1) < 0.11
    cell = lambda y, z: w.score[tuple((np.floor(w.uv(np.array([3, y, z])) / w.cell).astype(int) - w.lo).T)]
    assert cell(-1.3, 0.5) == 0 and cell(-1.3, 1.8) > 0 and cell(0.5, 1.0) < 0


def test_two_walls_on_one_plane():
    quads = [FLOOR_Q, CEIL_Q, ([4, -3.5, 0], [0, 2, 0], [0, 0, 2.5]), ([4, 1.5, 0], [0, 2, 0], [0, 0, 2.5])]
    assert len(walls(run(quads, [camera([0, 0, 1.2], a) for a in (0, 0.2, -0.2)]))) == 2


def test_cabinet_front_is_no_wall():
    quads = [FLOOR_Q, CEIL_Q, ([4, -4, 0], [0, 8, 0], [0, 0, 2.5]), ([3, -1, 0], [0, 2, 0], [0, 0, 1.5])]
    w, = walls(run(quads, [camera([0, 0, 1.2], a) for a in (0, 0.1)]))
    assert abs(abs(w.d) - 4) < 0.02


def test_camera_held_low():
    """Neither the ceiling nor the upper wall is ever seen: the wall counts, a cabinet the camera sees over does not."""
    quads = [FLOOR_Q, ([4, -5, 0], [0, 10, 0], [0, 0, 2.5]), ([2.5, -1, 0], [0, 2, 0], [0, 0, 0.9])]
    cams = []
    for y in (-2, 0, 2, 0.5, -0.5):
        T = camera([0, y, 1.3], 0)
        c, s = np.cos(0.6), np.sin(0.6)                     # looking down
        T[:3, :3] = T[:3, :3] @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
        cams.append(T)
    st = run(quads, cams)
    assert st.ceil_z is None and [round(abs(w.d), 1) for w in walls(st)] == [4.0]


def test_pieces_join_and_ids_follow():
    quads = [FLOOR_Q, CEIL_Q, ([3, -6, 0], [0, 12, 0], [0, 0, 2.5])]
    st = run(quads, [camera([0.5, y, 1.2], 0) for y in (-3.5, 3.5, 0, -2, 2)])   # both ends first, then the middle
    w, = walls(st)
    assert w.id == WALL0 and st.resolve(WALL0 + 1) == WALL0 and np.ptp(w.bounds()[:, 0]) > 9


def test_tilted_world():
    a = 0.15                                                # the world is tilted: up is not +z
    Q = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    st, T = Structure(up=Q @ [0, 0, 1]), camera([0, 0, 1.2], 0)
    W = np.eye(4)
    W[:3, :3], W[:3, 3] = Q @ T[:3, :3], Q @ T[:3, 3]
    st.frame(render(T, [FLOOR_Q, CEIL_Q, ([3, -3, 0], [0, 6, 0], [0, 0, 2.5])]), K, W)
    w, = walls(st)
    p = st.points(w.id) @ Q                                 # back in the untilted room
    assert abs(st.floor_z) < 0.02 and np.abs(p[:, 0] - 3).max() < 0.03


def test_export():
    quads = [FLOOR_Q, CEIL_Q, ([3, -3, 0], [0, 6, 0], [0, 0, 2.5])]
    st = run(quads, [camera([0, 0, 1.2], 0)])
    V, F, S = st.mesh()
    A, B, C = V[F[S == WALL0]].transpose(1, 0, 2)
    n = np.cross(B - A, C - A)
    assert np.allclose(np.linalg.norm(n, axis=1).sum() / 2, st.walls[WALL0].area) and (n @ [-1, 0, 0] > 0).all()
    with tempfile.TemporaryDirectory() as t:
        s = st.save(Path(t))
        assert s["walls"] == 1 and json.load(open(Path(t) / "structure.json"))["surfaces"][0]["kind"] == "floor"
        assert (Path(t) / "structure.ply").stat().st_size > 100


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
