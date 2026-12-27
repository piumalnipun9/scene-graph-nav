"""Talking to a robot (or a simulator) through ros2/sgn_bridge.py. No ROS needed on this side.
session.py: the whole pipeline while the robot walks; run.py: the same on the command line."""
from .client import Robot, RobotFrame, RobotPose

__all__ = ["Robot", "RobotFrame", "RobotPose"]
