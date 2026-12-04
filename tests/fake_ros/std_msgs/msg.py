from typing import ClassVar

from builtin_interfaces.msg import Time
from fake_message import Message


class Header(Message):
    _fields: ClassVar[dict] = {"stamp": Time, "frame_id": "string"}


class Bool(Message):
    _fields: ClassVar[dict] = {"data": "bool"}


class String(Message):
    _fields: ClassVar[dict] = {"data": "string"}


class Int32(Message):
    _fields: ClassVar[dict] = {"data": "int32"}


class Float64(Message):
    _fields: ClassVar[dict] = {"data": "float64"}


class Empty(Message):
    _fields: ClassVar[dict] = {}
