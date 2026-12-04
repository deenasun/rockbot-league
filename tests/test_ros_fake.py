"""The fake rclpy itself: timers in time order, delivery after every callback, rclpy's field type checks."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests" / "fake_ros"), str(ROOT / "ros2_ws" / "src" / "rockbot_ros")]

import rclpy  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402
from std_msgs.msg import Bool, Int32  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402


@pytest.fixture
def graph():
    rclpy.init()
    yield rclpy.get_graph()
    rclpy.shutdown()


class Talker(Node):
    def __init__(self, period, topic, events):
        super().__init__(f"talker_{topic.strip('/')}")
        self.events = events
        self.count = 0
        self.pub = self.create_publisher(Int32, topic, 10)
        self.create_timer(period, self.tick)

    def tick(self):
        self.count += 1
        self.events.append((self.get_name(), round(self.get_clock().now().nanoseconds * 1e-9, 3)))
        self.pub.publish(Int32(data=self.count))


class Listener(Node):
    def __init__(self, topic, events):
        super().__init__("listener")
        self.events = events
        self.create_subscription(Int32, topic, self.callback, 10)

    def callback(self, msg):
        self.events.append(("heard", msg.data, round(self.get_clock().now().nanoseconds * 1e-9, 3)))


def test_timers_fire_in_time_order_and_messages_arrive_at_once(graph):
    events = []
    Talker(0.2, "/slow", events)
    Talker(0.05, "/fast", events)
    Listener("/slow", events)
    graph.run_until(0.4)
    names = [event[0] for event in events if event[0] != "heard"]
    assert names.count("talker_fast") == 8 and names.count("talker_slow") == 2
    slow_first = events.index(("talker_slow", 0.2))
    assert events[slow_first + 1] == ("heard", 1, 0.2)
    assert events.index(("talker_slow", 0.2)) < events.index(("talker_fast", 0.2))


def test_field_types_are_checked_like_rclpy(graph):
    twist = Twist()
    with pytest.raises(AssertionError):
        twist.linear.x = 1
    with pytest.raises(AssertionError):
        twist.linear.x = np.float32(1.0)
    twist.linear.x = np.float64(1.0)
    with pytest.raises(AssertionError):
        Bool(data=np.bool_(True))
    scan = LaserScan()
    with pytest.raises(AssertionError):
        scan.ranges = np.ones(3)
    scan.ranges = [1.0, float("inf")]
    with pytest.raises(AttributeError):
        twist.linear.w = 0.0


def test_mismatched_topic_types_fail_loudly(graph):
    node = Node("mixed")
    node.create_publisher(Int32, "/topic", 10)
    with pytest.raises(TypeError):
        node.create_subscription(Bool, "/topic", lambda msg: None, 10)


def test_parameters_take_overrides_and_keep_their_type(graph):
    graph.parameter_overrides["configured"] = {"gain": 2.5, "count": 3}
    node = Node("configured")
    assert node.declare_parameter("gain", 1.0).value == 2.5
    assert node.declare_parameter("count", 1).value == 3
    graph.parameter_overrides["strict"] = {"gain": 2}
    strict = Node("strict")
    with pytest.raises(TypeError):
        strict.declare_parameter("gain", 1.0)


def test_service_call_and_async_client(graph):
    server = Node("server")
    calls = []

    def handle(request, response):
        calls.append(graph.time)
        response.success = True
        response.message = "done"
        return response

    server.create_service(Trigger, "/do_it", handle)
    assert graph.call("/do_it").message == "done"
    client = Node("client").create_client(Trigger, "/do_it")
    future = client.call_async(Trigger.Request())
    assert not future.done()
    graph.run_for(0.1)
    assert future.done() and future.result().success
    assert len(calls) == 2
