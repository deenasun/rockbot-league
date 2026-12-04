from builtin_interfaces.msg import Time
from fake_message import Message


class Clock(Message):
    _fields = {"clock": Time}
