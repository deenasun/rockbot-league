"""Save images straight from the overhead camera for calibration. Needs no field config, robot pose or lab package."""

import time

import cv2
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger

from rockbot_core.capture import CalibrationCapture

from .common import run


class CalibrationCaptureNode(Node):
    def __init__(self):
        super().__init__("calibration_capture")
        image_topic = self.declare_parameter("image_topic", "/overhead/image_raw").value
        output_dir = self.declare_parameter("output_dir", "data/calibration").value
        max_age = self.declare_parameter("max_image_age", 0.5).value
        self.capture = CalibrationCapture(output_dir, max_age)
        self.bridge = CvBridge()
        self.create_subscription(Image, image_topic, self.on_image, qos_profile_sensor_data)
        self.create_service(Trigger, "~/save", self.on_save)
        self.get_logger().info(
            f"Listening on {image_topic}; PNG directory: {self.capture.directory}"
        )
        self.get_logger().info("Call ~/save after positioning the checkerboard; Ctrl-C to finish.")

    def on_image(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.capture.observe(frame, stamp, time.monotonic())
        except (CvBridgeError, cv2.error, ValueError, TypeError) as exc:
            self.capture.invalidate(f"camera image rejected: {exc}")

    def on_save(self, request, response):
        try:
            now = self.get_clock().now().nanoseconds * 1e-9
            path = self.capture.save(now, time.monotonic())
            response.success, response.message = True, str(path)
            self.get_logger().info(f"Saved image {self.capture.count}: {path}")
        except (OSError, ValueError, cv2.error) as exc:
            response.success, response.message = False, str(exc)
        return response


def main(args=None):
    run(CalibrationCaptureNode, args)
