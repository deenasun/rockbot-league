from fake_message import Message
from geometry_msgs.msg import PoseStamped, PoseWithCovariance, TwistWithCovariance
from std_msgs.msg import Header


class Odometry(Message):
    _fields = {"header": Header, "child_frame_id": "string", "pose": PoseWithCovariance, "twist": TwistWithCovariance}


class Path(Message):
    _fields = {"header": Header, "poses": ("sequence", PoseStamped)}
