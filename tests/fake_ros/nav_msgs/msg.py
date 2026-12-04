from typing import ClassVar

from fake_message import Message
from geometry_msgs.msg import PoseStamped, PoseWithCovariance, TwistWithCovariance
from std_msgs.msg import Header


class Odometry(Message):
    _fields: ClassVar[dict] = {
        "header": Header,
        "child_frame_id": "string",
        "pose": PoseWithCovariance,
        "twist": TwistWithCovariance,
    }


class Path(Message):
    _fields: ClassVar[dict] = {"header": Header, "poses": ("sequence", PoseStamped)}
