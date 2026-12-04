"""Run these on the lab PC after colcon build. They use real ROS, so do not swap in local mocks."""

import pytest

pytest.importorskip("rclpy", reason="requires the lab ROS 2 Humble environment")
pytest.importorskip("rockbot_interfaces.msg", reason="build and source ros2_ws first")

from rockbot_ros.conversions import plan_from_msg, plan_to_msg, state_from_msg, state_to_msg

from rockbot_core.types import Pose2D, State, Trajectory


@pytest.mark.ros
def test_generated_ros_messages_preserve_observation_stamp_and_frame():
    state = State(
        123.125,
        Pose2D(0.5, 1.0, 0.3),
        (1.0, 1.0),
        (0.1, 0.0),
        ((1.8, 0.7), (1.8, 1.3)),
        frame="field",
    )
    assert state_from_msg(state_to_msg(state)) == state
    plan = Trajectory(state.stamp, state.robot, (state.robot,) * 8)
    assert plan_from_msg(plan_to_msg(plan)) == plan


@pytest.mark.ros
def test_disabled_navigator_does_not_publish_to_hardware():
    import rclpy
    from rockbot_ros.navigator import NavigatorNode

    rclpy.init(args=["--ros-args", "-p", "config_path:=config/field.yaml"])
    node = NavigatorNode()
    try:
        assert node.command_pub is None
        node.tick()  # With no inputs, the node should publish a stop command as its candidate, plus a status message.
    finally:
        node.destroy_node()
        rclpy.shutdown()
