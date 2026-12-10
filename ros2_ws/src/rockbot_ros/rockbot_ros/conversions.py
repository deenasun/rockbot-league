"""Convert between ROS messages and the rockbot_core data types. This is the only place that does so."""

import math

from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point, Twist, Vector3
from geometry_msgs.msg import Pose2D as PoseMsg
from rockbot_interfaces.msg import GameState, TimedTrajectory

from rockbot_core.types import Pose2D, State, Trajectory


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def stamp(value):
    ns = round(value * 1e9)
    return Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


def pose_to_msg(p):
    return PoseMsg(x=float(p.x), y=float(p.y), theta=float(p.theta))


def pose_from_msg(p):
    return Pose2D(p.x, p.y, p.theta)


def state_to_msg(s):
    m = GameState()
    m.header.stamp, m.header.frame_id = stamp(s.stamp), s.frame
    m.robot = pose_to_msg(s.robot)
    m.ball = Point(x=float(s.ball[0]), y=float(s.ball[1]))
    m.ball_velocity = Vector3(x=float(s.ball_velocity[0]), y=float(s.ball_velocity[1]))
    m.goal_posts = [Point(x=float(x), y=float(y)) for x, y in s.goal]
    m.robot_velocity = Vector3(x=float(s.robot_velocity[0]), z=float(s.robot_velocity[1]))
    m.defender_present = s.defender is not None
    if s.defender is not None:
        m.defender = Point(x=float(s.defender[0]), y=float(s.defender[1]))
    m.robot_observed_stamp = stamp(s.robot_observed_stamp)
    m.ball_observed_stamp = stamp(s.ball_observed_stamp)
    m.robot_observed_pose = pose_to_msg(s.robot_observed_pose)
    m.front_camera = s.front_stamp is not None
    if s.front_stamp is not None:
        m.front_stamp = stamp(s.front_stamp)
    m.front_ball_seen = s.front_ball is not None
    if s.front_ball is not None:
        m.front_ball = Point(x=float(s.front_ball[0]), y=float(s.front_ball[1]))
    m.valid, m.reason = s.valid, s.reason
    return m


def state_from_msg(m):
    return State(
        seconds(m.header.stamp),
        pose_from_msg(m.robot),
        (m.ball.x, m.ball.y),
        (m.ball_velocity.x, m.ball_velocity.y),
        tuple((p.x, p.y) for p in m.goal_posts),
        m.valid,
        m.reason,
        m.header.frame_id,
        robot_velocity=(m.robot_velocity.x, m.robot_velocity.z),
        defender=(m.defender.x, m.defender.y) if m.defender_present else None,
        robot_observed_stamp=seconds(m.robot_observed_stamp),
        ball_observed_stamp=seconds(m.ball_observed_stamp),
        robot_observed_pose=pose_from_msg(m.robot_observed_pose),
        front_stamp=seconds(m.front_stamp) if m.front_camera else None,
        front_ball=(m.front_ball.x, m.front_ball.y) if m.front_camera and m.front_ball_seen else None,
    )


def plan_to_msg(p):
    m = TimedTrajectory()
    m.header.stamp, m.header.frame_id = stamp(p.stamp), p.frame
    m.start = pose_to_msg(p.start)
    m.waypoints = [pose_to_msg(x) for x in p.poses]
    m.dt, m.planner = float(p.dt), p.planner
    return m


def plan_from_msg(m):
    return Trajectory(
        seconds(m.header.stamp),
        pose_from_msg(m.start),
        tuple(pose_from_msg(p) for p in m.waypoints),
        m.dt,
        m.planner,
        m.header.frame_id,
    )


def twist(command):
    msg = Twist()
    msg.linear.x, msg.angular.z = float(command.linear), float(command.angular)
    return msg


def planar_transform(transform):
    q, t = transform.rotation, transform.translation
    roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x**2 + q.y**2))
    pitch_sin = 2 * (q.w * q.y - q.z * q.x)
    if abs(roll) > 0.05 or abs(pitch_sin) > 0.05:
        raise ValueError("LiDAR frame is not approximately parallel to the field")
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
    return Pose2D(t.x, t.y, yaw)
