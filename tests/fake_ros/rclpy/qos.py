class ReliabilityPolicy:
    RELIABLE = 1
    BEST_EFFORT = 2


class HistoryPolicy:
    KEEP_LAST = 1
    KEEP_ALL = 2


class DurabilityPolicy:
    TRANSIENT_LOCAL = 1
    VOLATILE = 2


class QoSProfile:
    def __init__(
        self,
        *,
        depth=10,
        reliability=ReliabilityPolicy.RELIABLE,
        history=HistoryPolicy.KEEP_LAST,
        durability=DurabilityPolicy.VOLATILE,
    ):
        self.depth = depth
        self.reliability = reliability
        self.history = history
        self.durability = durability


qos_profile_sensor_data = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
qos_profile_system_default = QoSProfile()
