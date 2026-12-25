"""Check a running bridge with ros2/fake_robot.py behind it: python -m tests.ros2.check_bridge [host:port]"""
import sys
import time

import numpy as np

from sgn.core.camera import backproject
from sgn.live import Robot
from sgn.live.go_to import walk
from sgn.navigation.follow import FollowConfig

ROOM = np.array([[-3.0, -2.0, 0.0], [3.0, 2.0, 2.5]])


def on_the_walls(f):
    P = backproject(f.depth, f.K, f.c2w, np.ones(f.depth.shape, bool))
    return np.minimum(np.abs(P[:, None] - ROOM[None]).min((1, 2)), 9).max(), len(P)


def main():
    addr = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1:5601"
    with Robot(addr) as eye, Robot(addr) as legs:
        f = eye.frame()
        off, n = on_the_walls(f)
        assert n > 50000 and off < 0.01, (n, off)
        assert (f.depth[:5] == 0).all()
        legs.drive(0.3, 0.9)                                            # image poses while moving and turning
        worst, last, t0 = 0.0, f.n, time.time()
        while time.time() - t0 < 3:
            legs.drive(0.3, 0.9)
            f = eye.frame(after=last)
            assert f.n > last
            worst, last = max(worst, on_the_walls(f)[0]), f.n
        print("depth points to the walls while moving, worst (m): %.4f" % worst)
        assert worst < 0.03
        time.sleep(1.5)                                                 # no command: the bridge must stop the robot
        a = legs.pose()
        time.sleep(0.5)
        b = legs.pose()
        assert np.linalg.norm(a.p - b.p) < 0.01, "robot still moves without commands"
        p = legs.pose().p[:2]
        way = np.array([p, [2.0, 1.0], [-1.0, 1.0], [-1.5, -1.0]])
        outcome, track = walk(legs, way, 0.5, FollowConfig(), 60)
        end = legs.pose()
        print("walk:", outcome, "end error (m) %.3f, heading error %.3f" % (np.linalg.norm(end.p[:2] - way[-1]), end.yaw - 0.5))
        assert outcome == "arrived" and np.linalg.norm(end.p[:2] - way[-1]) < 0.2 and abs(end.yaw - 0.5) < 0.2
    print("ok")


if __name__ == "__main__":
    main()
