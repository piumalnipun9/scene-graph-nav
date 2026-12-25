"""Path follower on a simple robot, and the client against a stand-in for the ROS bridge."""
import socket
import threading

import numpy as np

from sgn.live import Robot, protocol
from sgn.navigation.follow import DONE, STUCK, Follower


def _simulate(f, x=0.0, y=0.0, yaw=0.0, gain=1.0, steps=4000, dt=0.05):
    out, v, w = [], 0.0, 0.0
    for k in range(steps):
        a, b = f.step(x, y, yaw, k * dt)
        if f.finished:
            break
        v, w = v + 0.3 * (gain * a - v), w + 0.3 * (gain * b - w)           # answers late, like a walking robot
        x, y, yaw = x + v * np.cos(yaw) * dt, y + v * np.sin(yaw) * dt, yaw + w * dt
        out.append((x, y, yaw))
    return np.array(out)


def test_follows_corners_and_faces_the_target():
    way = np.array([[0, 0], [2, 0], [2, 2], [0.5, 2.5]])
    f = Follower(way, yaw=-1.0)
    tr = _simulate(f, yaw=3.0)
    assert f.state == DONE
    assert np.hypot(*(tr[-1, :2] - way[-1])) < 0.2 and abs(tr[-1, 2] % (2 * np.pi) - (-1.0) % (2 * np.pi)) < 0.2
    seg = np.vstack([a + (b - a) * np.linspace(0, 1, 100)[:, None] for a, b in zip(way[:-1], way[1:])])
    assert np.linalg.norm(tr[:, None, :2] - seg[None], axis=-1).min(1).max() < 0.2


def test_blocked_robot_gives_up():
    f = Follower([[0, 0], [2, 0]])
    _simulate(f, gain=0.0)
    assert f.state == STUCK and f.step(0, 0, 0, 1e4) == (0.0, 0.0)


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


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
