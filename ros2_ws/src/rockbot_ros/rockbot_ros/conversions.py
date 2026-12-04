"""ROS messages to and from the numpy arrays and FieldState the rockbot modules use."""

import math

import numpy as np
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.time import Time

from rockbot.field import WAYPOINT_DT, FieldState


def yaw_to_quaternion(yaw):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def quaternion_to_yaw(orientation):
    return math.atan2(2.0 * (orientation.w * orientation.z + orientation.x * orientation.y),
                      1.0 - 2.0 * (orientation.y * orientation.y + orientation.z * orientation.z))


def stamp_to_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def seconds_to_stamp(seconds):
    return Time(nanoseconds=int(round(seconds * 1e9))).to_msg()


def set_pose(pose, x, y, theta):
    pose.position.x = float(x)
    pose.position.y = float(y)
    _, _, qz, qw = yaw_to_quaternion(float(theta))
    pose.orientation.z = qz
    pose.orientation.w = qw


def pose_to_array(pose):
    return np.array([pose.position.x, pose.position.y, quaternion_to_yaw(pose.orientation)])


def robot_odometry(stamp, pose, velocity):
    """Robot pose in the field frame, twist (v, w) in the robot's own frame."""
    msg = Odometry()
    msg.header.stamp = stamp
    msg.header.frame_id = "field"
    msg.child_frame_id = "base_footprint"
    set_pose(msg.pose.pose, pose[0], pose[1], pose[2])
    msg.twist.twist.linear.x = float(velocity[0])
    msg.twist.twist.angular.z = float(velocity[1])
    return msg


def ball_odometry(stamp, position, velocity):
    """Ball position and velocity, both in the field frame."""
    msg = Odometry()
    msg.header.stamp = stamp
    msg.header.frame_id = "field"
    msg.child_frame_id = "field"
    msg.pose.pose.position.x = float(position[0])
    msg.pose.pose.position.y = float(position[1])
    msg.twist.twist.linear.x = float(velocity[0])
    msg.twist.twist.linear.y = float(velocity[1])
    return msg


def field_state(robot, ball, defender=None):
    """FieldState from the latest /state/robot and /state/ball (Odometry) and /field/defender_pose (PoseStamped)."""
    return FieldState(
        time=stamp_to_seconds(robot.header.stamp),
        robot=pose_to_array(robot.pose.pose),
        robot_velocity=np.array([robot.twist.twist.linear.x, robot.twist.twist.angular.z]),
        ball=np.array([ball.pose.pose.position.x, ball.pose.pose.position.y]),
        ball_velocity=np.array([ball.twist.twist.linear.x, ball.twist.twist.linear.y]),
        defender=None if defender is None else pose_to_array(defender.pose),
    )


def waypoints_to_path(stamp, waypoints):
    """Path in the field frame; waypoint k is stamped stamp + (k + 1) * WAYPOINT_DT."""
    msg = Path()
    msg.header.stamp = stamp
    msg.header.frame_id = "field"
    start = stamp_to_seconds(stamp)
    for index, (x, y, theta) in enumerate(waypoints):
        pose = PoseStamped()
        pose.header.stamp = seconds_to_stamp(start + (index + 1) * WAYPOINT_DT)
        pose.header.frame_id = "field"
        set_pose(pose.pose, x, y, theta)
        msg.poses.append(pose)
    return msg


def path_to_waypoints(msg):
    return np.array([pose_to_array(pose.pose) for pose in msg.poses]).reshape(-1, 3)
