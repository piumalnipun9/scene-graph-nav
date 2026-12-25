#!/usr/bin/env python3
"""A stand-in for the simulator: a robot in an empty 6 x 4 x 2.5 m room, on the same ROS 2 topics. Needs no GPU.

For checking sgn_bridge.py and the path follower: python3 ros2/fake_robot.py & python3 ros2/sgn_bridge.py
"""
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

ROOM = np.array([[-3.0, -2.0, 0.0], [3.0, 2.0, 2.5]])
W, H, F = 320, 180, 160.0
MOUNT = np.array([[0, 0, 1, 0.35], [-1, 0, 0, 0.06], [0, -1, 0, 0.15], [0, 0, 0, 1.0]])


class FakeRobot(Node):
    def __init__(self):
        super().__init__("fake_robot")
        self.x, self.v, self.cmd, self.k = np.zeros(3), np.zeros(3), np.zeros(3), 0
        self.odom = self.create_publisher(Odometry, "/unitree_go2/odom", 10)
        self.rgb = self.create_publisher(Image, "/zed2i/zed_node/left/image_rect_color", 10)
        self.depth = self.create_publisher(Image, "/zed2i/zed_node/depth/depth_registered", 10)
        self.info = self.create_publisher(CameraInfo, "/zed2i/zed_node/left/camera_info", 10)
        self.create_subscription(Twist, "/unitree_go2/cmd_vel", self.on_cmd, 10)
        self.tf = StaticTransformBroadcaster(self)
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = "unitree_go2/base_link", "zed2i_left_camera_optical_frame"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = MOUNT[:3, 3]
        q = t.transform.rotation
        q.x, q.y, q.z, q.w = -0.5, 0.5, -0.5, 0.5
        self.tf.sendTransform(t)
        self.create_timer(0.02, self.tick)

    def on_cmd(self, m):
        self.cmd = np.array([m.linear.x, m.linear.y, m.angular.z])

    def tick(self):
        self.v += 0.15 * (self.cmd - self.v)
        c, s = np.cos(self.x[2]), np.sin(self.x[2])
        self.x += 0.02 * np.array([c * self.v[0] - s * self.v[1], s * self.v[0] + c * self.v[1], self.v[2]])
        now = self.get_clock().now().to_msg()
        o = Odometry()
        o.header.stamp, o.header.frame_id = now, "map"
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = float(self.x[0]), float(self.x[1]), 0.32
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = float(np.sin(self.x[2] / 2)), float(np.cos(self.x[2] / 2))
        self.odom.publish(o)
        self.k += 1
        if self.k % 5 == 0:
            self.images(now)

    def images(self, now):
        T = np.eye(4)
        c, s = np.cos(self.x[2]), np.sin(self.x[2])
        T[:2, :2], T[:3, 3] = [[c, -s], [s, c]], (self.x[0], self.x[1], 0.32)
        T = T @ MOUNT
        v, u = np.mgrid[0:H, 0:W]
        ray = np.stack([(u + 0.5 - W / 2) / F, (v + 0.5 - H / 2) / F, np.ones(u.shape)], -1) @ T[:3, :3].T
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.nanmin(np.where(ray > 0, ROOM[1] - T[:3, 3], ROOM[0] - T[:3, 3]) / ray, -1).astype(np.float32)
        d[:5] = np.inf                                  # as a sensor without a measurement
        rgb = np.repeat((255 * np.clip(d, 0, 8) / 8).astype(np.uint8)[..., None], 3, -1)
        for pub, a, enc, size in ((self.rgb, rgb, "rgb8", 3), (self.depth, d, "32FC1", 4)):
            m = Image()
            m.header.stamp, m.header.frame_id = now, "zed2i_left_camera_optical_frame"
            m.height, m.width, m.encoding, m.step, m.data = H, W, enc, W * size, a.tobytes()
            pub.publish(m)
        i = CameraInfo()
        i.header.stamp, i.height, i.width = now, H, W
        i.k = [F, 0.0, W / 2, 0.0, F, H / 2, 0.0, 0.0, 1.0]
        self.info.publish(i)


rclpy.init()
rclpy.spin(FakeRobot())
