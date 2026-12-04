"""Run these on the lab PC, after building and sourcing this project's ROS package."""

import cv2
import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy", reason="requires the lab ROS 2 environment")
pytest.importorskip("cv_bridge", reason="requires the lab cv_bridge installation")

from cv_bridge import CvBridge
from rockbot_ros.calibration_capture import CalibrationCaptureNode
from std_srvs.srv import Trigger


@pytest.mark.ros
def test_capture_works_without_field_config_or_robot_pose(tmp_path):
    rclpy.init(args=["--ros-args", "-p", f"output_dir:={tmp_path}"])
    node = CalibrationCaptureNode()
    try:
        empty = node.on_save(Trigger.Request(), Trigger.Response())
        assert not empty.success
        frame = np.full((30, 40, 3), (10, 50, 200), dtype=np.uint8)
        msg = CvBridge().cv2_to_imgmsg(frame, encoding="bgr8")
        msg.header.stamp = node.get_clock().now().to_msg()
        node.on_image(msg)
        saved = node.on_save(Trigger.Request(), Trigger.Response())
        assert saved.success, saved.message
        assert np.array_equal(cv2.imread(saved.message), frame)
        assert not node.on_save(Trigger.Request(), Trigger.Response()).success
    finally:
        node.destroy_node()
        rclpy.shutdown()
