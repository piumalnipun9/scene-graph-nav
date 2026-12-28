"""Path follower on a simple robot, and the client against a stand-in for the ROS bridge."""
import socket
import threading

import numpy as np

from sgn.live import Robot, protocol
from sgn.navigation.follow import DONE, STUCK, Follower


def _simulate(f, x=0.0, y=0.0, yaw=0.0, gain=1.0, drift=(0.0, 0.0), steps=4000, dt=0.05):
    """drift: speed (forward, left) the robot gets by itself while it turns, per rad/s."""
    out, v = [], np.zeros(3)
    for k in range(steps):
        cmd = np.array(f.step(x, y, yaw, k * dt))
        if f.finished:
            break
        v += 0.3 * (gain * cmd - v)                                         # answers late, like a walking robot
        a, b = v[0] + drift[0] * abs(v[2]), v[1] + drift[1] * abs(v[2])
        x, y = x + (a * np.cos(yaw) - b * np.sin(yaw)) * dt, y + (a * np.sin(yaw) + b * np.cos(yaw)) * dt
        yaw += v[2] * dt
        out.append((x, y, yaw))
    return np.array(out)


def test_follows_corners_and_faces_the_target():
    way = np.array([[0, 0], [2, 0], [2, 2], [0.5, 2.5]])
    seg = np.vstack([a + (b - a) * np.linspace(0, 1, 100)[:, None] for a, b in zip(way[:-1], way[1:])])
    for drift, most in (((0, 0), 0.15), ((0.25, 0), 0.2), ((-0.25, 0), 0.2), ((0, 0.25), 0.2), ((0, -0.25), 0.2)):
        f = Follower(way, yaw=-1.0)
        tr = _simulate(f, yaw=3.0, drift=drift)
        off = np.linalg.norm(tr[:, None, :2] - seg[None], axis=-1).min(1).max()
        assert f.state == DONE and off < most, (drift, f.state, off)
        assert np.hypot(*(tr[-1, :2] - way[-1])) < 0.25 and abs(tr[-1, 2] % (2 * np.pi) - (-1.0) % (2 * np.pi)) < 0.2


def test_path_that_comes_back_past_itself():
    way = np.array([[0, 0], [3, 0], [3, 0.4], [0, 0.4]])
    f = Follower(way)
    tr = _simulate(f)
    assert f.state == DONE and tr[:, 0].max() > 2.8 and np.hypot(*(tr[-1, :2] - way[-1])) < 0.2


def test_blocked_robot_gives_up():
    f = Follower([[0, 0], [2, 0]])
    _simulate(f, gain=0.0)
    assert f.state == STUCK and f.step(0, 0, 0, 1e4) == (0.0, 0.0, 0.0)


def test_only_a_turn_when_already_there():
    f = Follower([[1.0, 1.0]], yaw=1.5)
    _simulate(f, 1.0, 1.0)
    assert f.state == DONE


def test_client_and_protocol():
    srv = socket.create_server(("127.0.0.1", 0))
    got = []

    def serve():
        conn, _ = srv.accept()
        while True:
            try:
                q, _ = protocol.receive(conn)
            except ConnectionError:
                return
            got.append(q)
            if q["ask"] == "frame" and q["after"] >= 5:
                protocol.send(conn, {"n": 5})
            elif q["ask"] == "frame":
                protocol.send(conn, {"n": 5, "t": 1.5}, {"rgb": np.full((4, 6, 3), 7, np.uint8)[..., ::-1], "K": np.eye(3),
                                                         "depth": np.ones((4, 6), np.float32), "c2w": np.eye(4)})
            elif q.get("v") == [9.0, 0.0, 0.0]:
                protocol.send(conn, {"error": "too fast"})
            else:
                protocol.send(conn, {"t": 2.0}, {"T": np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1.0]])})
    threading.Thread(target=serve, daemon=True).start()
    with Robot("127.0.0.1:%d" % srv.getsockname()[1]) as r:
        f = r.frame()
        assert f.n == 5 and f.rgb.shape == (4, 6, 3) and (f.rgb == 7).all() and f.depth.dtype == np.float32
        assert r.frame(after=5) is None
        p = r.pose()
        assert np.allclose(p.p, [1, 2, 3]) and abs(p.yaw - np.pi / 2) < 1e-9
        try:
            r.drive(9.0, 0.0)
            raise AssertionError
        except RuntimeError as e:
            assert "too fast" in str(e)
    assert got[-1] == {"ask": "drive", "v": [0.0, 0.0, 0.0]}            # leaving the block stops the robot


def test_recording_gives_back_the_frames():
    import tempfile
    from pathlib import Path
    from sgn.data.base import open_sequence
    from sgn.data.record import Recorder
    rgb = np.repeat(np.linspace(0, 255, 64, dtype=np.uint8)[None, :, None], 48, 0).repeat(3, 2)
    depth, K = np.random.default_rng(0).uniform(0.3, 9.0, (48, 64)).astype(np.float32), np.diag([50.0, 50, 1])
    depth[:4] = 0
    with tempfile.TemporaryDirectory() as d:
        r = Recorder(Path(d) / "a")
        for i in range(3):
            c2w = np.eye(4)
            c2w[0, 3] = i
            r.add(rgb, depth, c2w, K)
        r.close()
        s = open_sequence(f"recorded:{d}/a")
        assert (s.n_frames, s.H, s.W) == (3, 48, 64) and s.pose(2)[0, 3] == 2 and r.error is None
        assert np.abs(s.depth(1) - depth).max() < 2e-4 and (s.depth(1)[:4] == 0).all()
        assert np.abs(s.rgb(1).astype(int) - rgb).max() < 12
        try:
            Recorder(Path(d) / "a")
            raise AssertionError("wrote into an older recording")
        except FileExistsError:
            pass


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
