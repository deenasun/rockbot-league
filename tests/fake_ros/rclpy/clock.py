import fake_executor

from rclpy.clock_type import ClockType
from rclpy.time import Time


class Clock:
    """A node's ROS_TIME clock, matching rclpy.

    It reads the fake graph's simulated time. If the node has use_sim_time set, it reads the latest /clock message instead, and is zero until the first one arrives.
    """

    def __init__(self, node=None, clock_type=ClockType.ROS_TIME):
        self.node = node
        self.clock_type = clock_type

    def now(self):
        graph = fake_executor.graph()
        use_sim_time = self.node is not None and self.node.get_parameter("use_sim_time").value
        return Time(
            nanoseconds=graph.sim_time_ns if use_sim_time else graph.time_ns,
            clock_type=self.clock_type,
        )
