from typing import ClassVar

from fake_message import Message
from std_msgs.msg import Header


class Vector3(Message):
    _fields: ClassVar[dict] = {"x": "float64", "y": "float64", "z": "float64"}


class Point(Message):
    _fields: ClassVar[dict] = {"x": "float64", "y": "float64", "z": "float64"}


class Quaternion(Message):
    _fields: ClassVar[dict] = {"x": "float64", "y": "float64", "z": "float64", "w": "float64"}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if "w" not in kwargs:
            self.w = 1.0


class Pose(Message):
    _fields: ClassVar[dict] = {"position": Point, "orientation": Quaternion}


class PoseStamped(Message):
    _fields: ClassVar[dict] = {"header": Header, "pose": Pose}


class PoseArray(Message):
    _fields: ClassVar[dict] = {"header": Header, "poses": ("sequence", Pose)}


class PointStamped(Message):
    _fields: ClassVar[dict] = {"header": Header, "point": Point}


class Twist(Message):
    _fields: ClassVar[dict] = {"linear": Vector3, "angular": Vector3}


class PoseWithCovariance(Message):
    _fields: ClassVar[dict] = {"pose": Pose, "covariance": ("array", "float64", 36)}


class TwistWithCovariance(Message):
    _fields: ClassVar[dict] = {"twist": Twist, "covariance": ("array", "float64", 36)}


class Pose2D(Message):
    _fields: ClassVar[dict] = {"x": "float64", "y": "float64", "theta": "float64"}
