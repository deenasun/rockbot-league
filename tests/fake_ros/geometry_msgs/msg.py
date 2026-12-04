from fake_message import Message
from std_msgs.msg import Header


class Vector3(Message):
    _fields = {"x": "float64", "y": "float64", "z": "float64"}


class Point(Message):
    _fields = {"x": "float64", "y": "float64", "z": "float64"}


class Quaternion(Message):
    _fields = {"x": "float64", "y": "float64", "z": "float64", "w": "float64"}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if "w" not in kwargs:
            self.w = 1.0


class Pose(Message):
    _fields = {"position": Point, "orientation": Quaternion}


class PoseStamped(Message):
    _fields = {"header": Header, "pose": Pose}


class PoseArray(Message):
    _fields = {"header": Header, "poses": ("sequence", Pose)}


class PointStamped(Message):
    _fields = {"header": Header, "point": Point}


class Twist(Message):
    _fields = {"linear": Vector3, "angular": Vector3}


class PoseWithCovariance(Message):
    _fields = {"pose": Pose, "covariance": ("array", "float64", 36)}


class TwistWithCovariance(Message):
    _fields = {"twist": Twist, "covariance": ("array", "float64", 36)}
