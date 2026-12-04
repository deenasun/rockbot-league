from rclpy.clock_type import ClockType
from rclpy.duration import Duration


class Time:
    """A copy of rclpy's Time. Time() uses SYSTEM_TIME, while a node's clock and from_msg() give ROS_TIME. Comparing or subtracting the two kinds raises an error."""

    def __init__(self, *, seconds=0, nanoseconds=0, clock_type=ClockType.SYSTEM_TIME):
        self.nanoseconds = round(seconds * 1e9) + int(nanoseconds)
        self.clock_type = clock_type

    def to_msg(self):
        from builtin_interfaces.msg import Time as TimeMessage

        return TimeMessage(
            sec=self.nanoseconds // 1_000_000_000, nanosec=self.nanoseconds % 1_000_000_000
        )

    @classmethod
    def from_msg(cls, msg, clock_type=ClockType.ROS_TIME):
        return cls(nanoseconds=msg.sec * 1_000_000_000 + msg.nanosec, clock_type=clock_type)

    def seconds_nanoseconds(self):
        return self.nanoseconds // 1_000_000_000, self.nanoseconds % 1_000_000_000

    def check(self, other, verb):
        if not isinstance(other, Time):
            raise TypeError(f"Can't {verb} Time and {type(other).__name__}")
        if other.clock_type != self.clock_type:
            raise TypeError(f"Can't {verb} times with different clock types")

    def __sub__(self, other):
        if isinstance(other, Duration):
            return Time(
                nanoseconds=self.nanoseconds - other.nanoseconds, clock_type=self.clock_type
            )
        self.check(other, "subtract")
        return Duration(nanoseconds=self.nanoseconds - other.nanoseconds)

    def __add__(self, other):
        if not isinstance(other, Duration):
            raise TypeError("Time can only be added to a Duration")
        return Time(nanoseconds=self.nanoseconds + other.nanoseconds, clock_type=self.clock_type)

    def __eq__(self, other):
        self.check(other, "compare")
        return self.nanoseconds == other.nanoseconds

    def __lt__(self, other):
        self.check(other, "compare")
        return self.nanoseconds < other.nanoseconds

    def __le__(self, other):
        self.check(other, "compare")
        return self.nanoseconds <= other.nanoseconds

    def __gt__(self, other):
        self.check(other, "compare")
        return self.nanoseconds > other.nanoseconds

    def __ge__(self, other):
        self.check(other, "compare")
        return self.nanoseconds >= other.nanoseconds
