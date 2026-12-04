from typing import ClassVar

from fake_message import Message


class Time(Message):
    _fields: ClassVar[dict] = {"sec": "int32", "nanosec": "uint32"}


class Duration(Message):
    _fields: ClassVar[dict] = {"sec": "int32", "nanosec": "uint32"}
