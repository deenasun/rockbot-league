import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Trigger

from rockbot.sensing.field_tracker import BALL_LOWER, BALL_UPPER, locate, make_detector
from rockbot_ros.conversions import set_pose


class FieldTracker(Node):
    def __init__(self):
        super().__init__("field_tracker")

        self.declare_parameter("image_topic", "/overhead/image_raw")
        self.declare_parameter("camera_info_topic", "/overhead/camera_info")
        self.declare_parameter("ball_lower", list(BALL_LOWER))   # HSV, tune these to the real ball and lights
        self.declare_parameter("ball_upper", list(BALL_UPPER))
        image_topic = self.get_parameter("image_topic").value
        camera_info_topic = self.get_parameter("camera_info_topic").value
        self.ball_lower = tuple(self.get_parameter("ball_lower").value)
        self.ball_upper = tuple(self.get_parameter("ball_upper").value)

        self.bridge = CvBridge()
        self.detector = make_detector()
        self.camera_matrix = None
        self.distortion = None
        self.calibration = None
        self.frames = 0
        self.robot_frames = 0
        self.ball_frames = 0

        self.create_subscription(Image, image_topic, self.image_callback, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, camera_info_topic, self.camera_info_callback, qos_profile_sensor_data)
        self.robot_pub = self.create_publisher(PoseStamped, "/field/robot_pose", 10)
        self.defender_pub = self.create_publisher(PoseStamped, "/field/defender_pose", 10)
        self.ball_pub = self.create_publisher(PointStamped, "/field/ball", 10)
        self.create_service(Trigger, "/field_tracker/recalibrate", self.recalibrate_callback)

        self.get_logger().info(f"field tracker: image={image_topic} camera_info={camera_info_topic}")

    def camera_info_callback(self, msg):
        if self.camera_matrix is None:
            self.get_logger().info(f"camera info: {msg.width}x{msg.height}")
        self.camera_matrix = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.distortion = np.array(msg.d, dtype=np.float64)

    def recalibrate_callback(self, request, response):
        self.calibration = None
        response.success = True
        response.message = "waiting for the four corner tags"
        return response

    def image_callback(self, msg):
        if self.camera_matrix is None:
            self.get_logger().warn("no camera info yet", throttle_duration_sec=5.0)
            return
        image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        result = locate(image, self.camera_matrix, self.distortion, self.calibration, self.detector,
                        self.ball_lower, self.ball_upper)
        if result["calibration"] is None:
            self.get_logger().warn(f"corner tags not all visible, saw {result['tags']}", throttle_duration_sec=5.0)
            return
        if self.calibration is None:
            camera = result["calibration"]["camera"]
            self.get_logger().info(f"calibrated: camera at ({camera[0]:.3f}, {camera[1]:.3f}, {camera[2]:.3f})")
            self.calibration = result["calibration"]

        self.frames += 1
        if result["robot"] is not None:
            self.robot_frames += 1
            self.robot_pub.publish(self.pose_message(msg.header.stamp, result["robot"]))
        if result["defender"] is not None:
            self.defender_pub.publish(self.pose_message(msg.header.stamp, result["defender"]))
        if result["ball"] is not None:
            self.ball_frames += 1
            ball = PointStamped()
            ball.header.stamp = msg.header.stamp
            ball.header.frame_id = "field"
            ball.point.x = float(result["ball"][0])
            ball.point.y = float(result["ball"][1])
            self.ball_pub.publish(ball)

    def pose_message(self, stamp, pose):
        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = "field"
        set_pose(msg.pose, pose[0], pose[1], pose[2])
        return msg


def main(args=None):
    rclpy.init(args=args)
    node = FieldTracker()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
