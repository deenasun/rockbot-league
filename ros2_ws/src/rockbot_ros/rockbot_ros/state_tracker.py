import cv2
from cv_bridge import CvBridge, CvBridgeError
from rclpy.qos import qos_profile_sensor_data
from rockbot_interfaces.msg import GameState
from sensor_msgs.msg import Image

from rockbot.perception import Tracker

from .common import ConfiguredNode, run
from .conversions import seconds, state_to_msg


class StateTrackerNode(ConfiguredNode):
    def __init__(self):
        super().__init__("state_tracker")
        self.tracker, self.bridge = Tracker(self.cfg), CvBridge()
        self.pub = self.create_publisher(GameState, "state", 1)
        self.create_subscription(Image, "image", self.on_image, qos_profile_sensor_data)
        self.last_reason = None

    def on_image(self, msg):
        timestamp = seconds(msg.header.stamp)
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            state = self.tracker.update(image, timestamp)
        except (CvBridgeError, cv2.error, ValueError, TypeError) as exc:
            state = self.tracker.invalid(timestamp, f"image conversion/detection failed: {exc}")
        self.pub.publish(state_to_msg(state))
        if state.reason != self.last_reason:
            self.get_logger().info(state.reason or "field tracking valid")
            self.last_reason = state.reason


def main(args=None):
    run(StateTrackerNode, args)
