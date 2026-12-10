"""Publish the game state from the overhead camera, filling short gaps with the robot's odometry and IMU."""

import math
import os

import cv2
from cv_bridge import CvBridge, CvBridgeError
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from rockbot_interfaces.msg import GameState
from sensor_msgs.msg import Image, Imu
from std_srvs.srv import Trigger

from rockbot_core.perception import Tracker

from .common import ConfiguredNode, run
from .conversions import seconds, state_to_msg


class StateTrackerNode(ConfiguredNode):
    def __init__(self):
        super().__init__("state_tracker")
        # the last full field measurement, kept beside the field config, stands in when a corner tag stays hidden
        saved_field = os.path.join(os.path.dirname(self.config_path), "field_measurement.local.json")
        # plain:=true goes back to taking each camera fix of the robot as it is, as on Dec 6, instead of blending it with odometry
        smooth = not self.declare_parameter("plain", False).value
        self.tracker, self.bridge = Tracker(self.cfg, saved_field, smooth=smooth), CvBridge()
        self.pub = self.create_publisher(GameState, "state", 1)
        self.create_subscription(Image, "image", self.on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, "odom", self.on_odometry, qos_profile_sensor_data)
        self.create_subscription(Imu, "imu", self.on_imu, qos_profile_sensor_data)
        self.create_service(Trigger, "reset_calibration", self.on_reset)
        self.create_timer(self.limits.control_dt, self.tick)
        self.last_reason = None
        self.image_error = ""

    def on_image(self, msg):
        timestamp = seconds(msg.header.stamp)
        now = self.get_clock().now().nanoseconds * 1e-9
        if timestamp > now:
            self.image_error = "future image timestamp"
            return
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            state = self.tracker.update(image, timestamp)
            self.image_error = state.reason if "timestamp" in state.reason else ""
        except (CvBridgeError, cv2.error, ValueError, TypeError) as exc:
            self.image_error = f"image conversion/detection failed: {exc}"

    def on_odometry(self, msg):
        stamp = seconds(msg.header.stamp)
        if stamp <= self.get_clock().now().nanoseconds * 1e-9:
            self.tracker.update_odometry(stamp, msg.twist.twist.linear.x, msg.twist.twist.angular.z)

    def on_imu(self, msg):
        stamp = seconds(msg.header.stamp)
        if stamp <= self.get_clock().now().nanoseconds * 1e-9:
            self.tracker.update_imu(stamp, msg.angular_velocity.z)

    def on_reset(self, request, response):
        self.tracker.reset()
        self.image_error = ""
        response.success = True
        response.message = "calibration and goal cleared; waiting for camera observations"
        return response

    def tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        state = (
            self.tracker.invalid(now, self.image_error)
            if self.image_error
            else self.tracker.predict(now)
        )
        self.pub.publish(state_to_msg(state))
        if state.reason != self.last_reason:
            self.get_logger().info(state.reason or "field tracking valid")
            self.last_reason = state.reason
        error = self.tracker.estimator.heading_error
        if error is not None and abs(error) > math.radians(15):
            self.get_logger().warning(
                f"the robot tag's heading is {math.degrees(error):+.0f} degrees off the direction the robot drives: "
                "run scripts/tag_offset_check.py in preview and set tags.mounting_yaw",
                throttle_duration_sec=5.0,
            )


def main(args=None):
    run(StateTrackerNode, args)
