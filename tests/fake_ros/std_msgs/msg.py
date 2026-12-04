from builtin_interfaces.msg import Time
from fake_message import Message


class Header(Message):
    _fields = {"stamp": Time, "frame_id": "string"}


class Bool(Message):
    _fields = {"data": "bool"}


class String(Message):
    _fields = {"data": "string"}


class Int32(Message):
    _fields = {"data": "int32"}


class Float64(Message):
    _fields = {"data": "float64"}


class Empty(Message):
    _fields = {}
