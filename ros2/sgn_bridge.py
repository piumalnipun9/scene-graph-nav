#!/usr/bin/env python3
"""ROS 2 side of sgn: camera images, depth and odometry out, speed commands in, over one TCP port.

Runs where ROS runs (the robot, or the simulator's container), with ROS's own Python:
  source /opt/ros/humble/setup.bash && python3 ros2/sgn_bridge.py [--port 5601] [--host 127.0.0.1]

Anyone who can reach the port can drive the robot: it listens on this machine only unless --host says otherwise.
The robot is stopped when no command came for --timeout seconds (wall clock), and when this program ends.
Topics default to the Isaac Sim Go2 with a ZED 2i; the camera's place on the robot is read from /tf_static.
"""
import argparse
import bisect
import collections
import importlib.util
import pathlib
import socket
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_msgs.msg import TFMessage

_file = pathlib.Path(__file__).resolve().parent.parent / "sgn/live/protocol.py"     # without sgn's other imports
_spec = importlib.util.spec_from_file_location("sgn_protocol", str(_file))
protocol = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(protocol)


def matrix(p, q):
    """Position and quaternion messages -> 4x4."""
    x, y, z, w = q.x, q.y, q.z, q.w
    n = 2.0 / max(x * x + y * y + z * z + w * w, 1e-12)
    T = np.eye(4)
    T[:3, :3] = [[1 - n * (y * y + z * z), n * (x * y - z * w), n * (x * z + y * w)],
                 [n * (x * y + z * w), 1 - n * (x * x + z * z), n * (y * z - x * w)],
                 [n * (x * z - y * w), n * (y * z + x * w), 1 - n * (x * x + y * y)]]
    T[:3, 3] = p.x, p.y, p.z
    return T


def between(a, b, s):
    """Pose a fraction s of the way from a to b (close together: a linear mix, made a rotation again)."""
    T = (1 - s) * a + s * b
    u, _, v = np.linalg.svd(T[:3, :3])
    T[:3, :3] = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
    return T


def stamp(m):
    return m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec


def pixels(m):
    """Image message -> rgb uint8 [H, W, 3] or depth float32 metres [H, W]."""
    kind = {"rgb8": (np.uint8, 3), "bgr8": (np.uint8, 3), "rgba8": (np.uint8, 4), "bgra8": (np.uint8, 4),
            "32FC1": (np.float32, 1), "16UC1": (np.uint16, 1)}[m.encoding]
    row = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)
    a = row[:, :m.width * kind[1] * np.dtype(kind[0]).itemsize].copy().view(kind[0])
    if kind[1] == 1:
        d = a.astype(np.float32) * (0.001 if m.encoding == "16UC1" else 1.0)
        return np.where(np.isfinite(d) & (d > 0), d, 0).astype(np.float32)
    a = a.reshape(m.height, m.width, kind[1])[..., :3]
    return a[..., ::-1] if m.encoding.startswith("bgr") else a


class Bridge(Node):
    def __init__(self, a):
        super().__init__("sgn_bridge")
        self.a = a
        self.cond = threading.Condition()
        self.rgb = collections.OrderedDict()        # recent messages by stamp, until their partner arrives
        self.depth = collections.OrderedDict()
        self.odom = collections.deque(maxlen=400)   # (stamp, 4x4)
        self.K, self.mount = None, None
        self.pair, self.n = None, 0                 # newest (rgb message, depth message) and its counter
        self.last_cmd, self.moving = 0.0, False
        self.pub = self.create_publisher(Twist, a.cmd, 10)
        q = qos_profile_sensor_data
        # an image is thousands of packets: with best effort, one lost packet loses it (4 of 5 depth images in Isaac Sim)
        big = q if a.best_effort else QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Image, a.rgb, lambda m: self.on_image(self.rgb, m), big)
        self.create_subscription(Image, a.depth, lambda m: self.on_image(self.depth, m), big)
        self.create_subscription(CameraInfo, a.info, self.on_info, q)
        self.create_subscription(Odometry, a.odom, self.on_odom, q)
        self.create_subscription(TFMessage, "/tf_static", self.on_tf,
                                 QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        threading.Thread(target=self.watch, daemon=True).start()

    # ---- ROS -> memory
    def on_info(self, m):
        self.K = np.array(m.k, float).reshape(3, 3)

    def on_tf(self, m):
        for t in m.transforms:
            if t.child_frame_id.strip("/") == self.a.camera_frame:
                self.mount = matrix(t.transform.translation, t.transform.rotation)

    def on_odom(self, m):
        with self.cond:
            t = stamp(m)
            if self.odom and t < self.odom[-1][0] - 1.0:        # the simulator started again
                self.odom.clear()
            self.odom.append((t, matrix(m.pose.pose.position, m.pose.pose.orientation)))

    def on_image(self, box, m):
        with self.cond:
            key = (m.header.stamp.sec, m.header.stamp.nanosec)
            box[key] = m
            while len(box) > 10:
                box.popitem(last=False)
            if key in self.rgb and key in self.depth:
                self.pair = (self.rgb.pop(key), self.depth.pop(key))
                self.n += 1
                self.cond.notify_all()

    # ---- driving
    def command(self, v):
        t = Twist()
        t.linear.x, t.linear.y, t.angular.z = (float(np.clip(x, -b, b)) for x, b in
                                               zip(v, (self.a.max_speed, self.a.max_speed, self.a.max_turn)))
        self.pub.publish(t)

    def watch(self):
        while True:
            time.sleep(0.05)
            if self.moving and time.monotonic() - self.last_cmd > self.a.timeout:
                self.get_logger().warn("no command: stopping the robot")
                self.moving = False
                for _ in range(3):
                    self.command((0, 0, 0))

    # ---- answers
    def pose_at(self, t=None):
        """(stamp, base pose) at time t, between the two odometry messages around it; the newest without t."""
        with self.cond:
            od = list(self.odom)
        if not od:
            raise RuntimeError("no odometry on " + self.a.odom)
        i = len(od) if t is None else bisect.bisect_left([o[0] for o in od], t)
        if i == 0 or i == len(od):
            o = od[min(i, len(od) - 1)]
            if t is not None and abs(o[0] - t) > 0.2:
                raise RuntimeError("no odometry at the time of the image (%.2f s apart)" % (o[0] - t))
            return o
        (t0, a), (t1, b) = od[i - 1], od[i]
        return t, between(a, b, (t - t0) / max(t1 - t0, 1e-9))

    def frame(self, after):
        with self.cond:
            self.cond.wait_for(lambda: self.pair is not None and self.n > after, timeout=5.0)
            pair, n = self.pair, self.n
        if pair is None or n <= after:
            return {"n": n}, {}
        if self.K is None or self.mount is None:
            raise RuntimeError("no camera info yet" if self.K is None else
                               "no transform to %s on /tf_static" % self.a.camera_frame)
        t = stamp(pair[0])
        _, base = self.pose_at(t)
        return {"n": n, "t": t}, {"rgb": pixels(pair[0]), "depth": pixels(pair[1]), "K": self.K, "c2w": base @ self.mount}

    def answer(self, q):
        if q["ask"] == "frame":
            return self.frame(int(q.get("after", -1)))
        if q["ask"] == "drive":
            v = [float(x) for x in q["v"]]
            if not np.isfinite(v).all():
                raise ValueError("speed is not a number")
            self.last_cmd, self.moving = time.monotonic(), any(v)
            self.command(v)
        elif q["ask"] != "pose":
            raise ValueError("unknown request")
        t, T = self.pose_at()
        return {"t": t}, {"T": T}

    def serve(self, conn):
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while True:
                try:
                    q, _ = protocol.receive(conn)
                    try:
                        head, arrays = self.answer(q)
                    except (RuntimeError, ValueError, KeyError) as e:
                        head, arrays = {"error": str(e)}, {}
                    protocol.send(conn, head, arrays)
                except (OSError, ValueError):
                    return


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5601)
    ap.add_argument("--timeout", type=float, default=0.5)
    ap.add_argument("--max_speed", type=float, default=0.8, help="m/s, whatever the other side asks for")
    ap.add_argument("--max_turn", type=float, default=1.0, help="rad/s")
    ap.add_argument("--rgb", default="/zed2i/zed_node/left/image_rect_color")
    ap.add_argument("--depth", default="/zed2i/zed_node/depth/depth_registered")
    ap.add_argument("--info", default="/zed2i/zed_node/left/camera_info")
    ap.add_argument("--odom", default="/unitree_go2/odom")
    ap.add_argument("--cmd", default="/unitree_go2/cmd_vel")
    ap.add_argument("--camera_frame", default="zed2i_left_camera_optical_frame")
    ap.add_argument("--best_effort", action="store_true", help="for a camera that does not publish images reliably")
    a = ap.parse_args()
    rclpy.init()
    node = Bridge(a)
    srv = socket.create_server((a.host, a.port))

    def accept():
        while True:
            conn, who = srv.accept()
            node.get_logger().info("connected: %s" % (who,))
            threading.Thread(target=node.serve, args=(conn,), daemon=True).start()
    threading.Thread(target=accept, daemon=True).start()
    node.get_logger().info("sgn bridge on %s:%d" % (a.host, a.port))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.command((0, 0, 0))
            time.sleep(0.2)
            rclpy.shutdown()


if __name__ == "__main__":
    main()
