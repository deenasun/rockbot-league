from fake_message import Message


class Time(Message):
    _fields = {"sec": "int32", "nanosec": "uint32"}


class Duration(Message):
    _fields = {"sec": "int32", "nanosec": "uint32"}
