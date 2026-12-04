"""Check the ROS nodes against a fake ROS graph. This does not test the real middleware (DDS) or the colcon build."""

import sys
from pathlib import Path

sys.path[:0] = [
    str(Path(__file__).parent / "fake_ros"),
    str(Path("ros2_ws/src/rockbot_ros").resolve()),
]
import fake_executor
import rclpy
from rockbot_ros.conversions import state_from_msg, state_to_msg

from rockbot_core.types import Pose2D, State

s = State(
    10.2,
    Pose2D(-0.4, 0, 0),
    (0, 0),
    (0, 0),
    ((1, -0.2), (1, 0.2)),
    robot_velocity=(0.1, 0.2),
    defender=(0.4, 0.3),
    robot_observed_stamp=10,
    ball_observed_stamp=10.1,
    robot_observed_pose=Pose2D(-0.42, 0, 0),
)
assert state_from_msg(state_to_msg(s)) == s

rclpy.init()
graph = fake_executor.graph()
graph.parameter_overrides = {
    "state_tracker": {"config_path": "config/field.yaml"},
    "navigator": {"config_path": "config/field.yaml"},
}
from rockbot_ros.state_tracker import StateTrackerNode

node = StateTrackerNode()
assert hasattr(node, "on_odometry") and hasattr(node, "tick")
node.tracker.estimator.observe(0, robot=Pose2D(-0.5, 0, 0), ball=(0, 0), goal=((1, -0.2), (1, 0.2)))
node.tracker.update_odometry(0, 0.1, 0)
graph.time_ns = 100_000_000
node.tick()
assert node.tracker.predict(0.1).valid
graph.time_ns = 1_000_000_000
node.tick()
assert not node.tracker.predict(1).valid
from rockbot_ros.navigator import NavigatorNode

nav = NavigatorNode()
assert nav.command_pub is None
from std_srvs.srv import SetBool

assert nav.on_estop(SetBool.Request(data=True), SetBool.Response()).success
assert nav.estop
nav.tick()
from rockbot_ros.recorder import demonstration_source

assert demonstration_source("auto", False, "flow") == "teleop"
assert demonstration_source("auto", True, "flow") == "flow"
for source, motion in [("teleop", True), ("pilot", False)]:
    try:
        demonstration_source(source, motion, "geometric")
    except ValueError:
        pass
    else:
        raise AssertionError(f"{source} accepted with enable_motion={motion}")
node.destroy_node()
nav.destroy_node()
rclpy.shutdown()
print("ROS adapter contract checks passed")
