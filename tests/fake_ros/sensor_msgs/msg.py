from typing import ClassVar

from fake_message import Message
from geometry_msgs.msg import Quaternion, Vector3
from std_msgs.msg import Header


class Imu(Message):
    _fields: ClassVar[dict] = {
        "header": Header,
        "orientation": Quaternion,
        "orientation_covariance": ("array", "float64", 9),
        "angular_velocity": Vector3,
        "angular_velocity_covariance": ("array", "float64", 9),
        "linear_acceleration": Vector3,
        "linear_acceleration_covariance": ("array", "float64", 9),
    }


class LaserScan(Message):
    _fields: ClassVar[dict] = {
        "header": Header,
        "angle_min": "float32",
        "angle_max": "float32",
        "angle_increment": "float32",
        "time_increment": "float32",
        "scan_time": "float32",
        "range_min": "float32",
        "range_max": "float32",
        "ranges": ("sequence", "float32"),
        "intensities": ("sequence", "float32"),
    }


class Image(Message):
    _fields: ClassVar[dict] = {
        "header": Header,
        "height": "uint32",
        "width": "uint32",
        "encoding": "string",
        "is_bigendian": "uint8",
        "step": "uint32",
        "data": ("sequence", "uint8"),
    }


class RegionOfInterest(Message):
    _fields: ClassVar[dict] = {
        "x_offset": "uint32",
        "y_offset": "uint32",
        "height": "uint32",
        "width": "uint32",
        "do_rectify": "bool",
    }


class CameraInfo(Message):
    _fields: ClassVar[dict] = {
        "header": Header,
        "height": "uint32",
        "width": "uint32",
        "distortion_model": "string",
        "d": ("sequence", "float64"),
        "k": ("array", "float64", 9),
        "r": ("array", "float64", 9),
        "p": ("array", "float64", 12),
        "binning_x": "uint32",
        "binning_y": "uint32",
        "roi": RegionOfInterest,
    }
