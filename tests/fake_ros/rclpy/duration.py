class Duration:
    def __init__(self, *, seconds=0, nanoseconds=0):
        self.nanoseconds = round(seconds * 1e9) + int(nanoseconds)

    def __eq__(self, other):
        return isinstance(other, Duration) and self.nanoseconds == other.nanoseconds

    def __lt__(self, other):
        return self.nanoseconds < other.nanoseconds

    def __le__(self, other):
        return self.nanoseconds <= other.nanoseconds

    def __gt__(self, other):
        return self.nanoseconds > other.nanoseconds

    def __ge__(self, other):
        return self.nanoseconds >= other.nanoseconds

    def to_msg(self):
        from builtin_interfaces.msg import Duration as DurationMessage

        return DurationMessage(
            sec=self.nanoseconds // 1_000_000_000, nanosec=self.nanoseconds % 1_000_000_000
        )
