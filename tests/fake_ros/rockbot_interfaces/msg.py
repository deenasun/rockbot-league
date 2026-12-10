from typing import ClassVar

from builtin_interfaces.msg import Time
from fake_message import Message
from geometry_msgs.msg import Point, Pose2D, Vector3
from std_msgs.msg import Header


class GameState(Message):
    _fields: ClassVar[dict] = {
        "header": Header,
        "robot": Pose2D,
        "ball": Point,
        "ball_velocity": Vector3,
        "goal_posts": ("sequence", Point),
        "valid": "bool",
        "reason": "string",
        "robot_velocity": Vector3,
        "defender": Point,
        "defender_present": "bool",
        "robot_observed_stamp": Time,
        "ball_observed_stamp": Time,
        "robot_observed_pose": Pose2D,
        "front_camera": "bool",
        "front_stamp": Time,
        "front_ball_seen": "bool",
        "front_ball": Point,
    }


class TimedTrajectory(Message):
    _fields: ClassVar[dict] = {
        "header": Header,
        "start": Pose2D,
        "waypoints": ("sequence", Pose2D),
        "dt": "float64",
        "planner": "string",
    }
