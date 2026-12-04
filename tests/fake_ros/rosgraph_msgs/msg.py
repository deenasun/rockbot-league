from typing import ClassVar

from builtin_interfaces.msg import Time
from fake_message import Message


class Clock(Message):
    _fields: ClassVar[dict] = {"clock": Time}
