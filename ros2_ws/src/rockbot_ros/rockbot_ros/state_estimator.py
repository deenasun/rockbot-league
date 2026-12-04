import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from std_msgs.msg import Int32

from rockbot.field import CONTROL_DT
from rockbot.sensing.ball_filter import BallFilter
from rockbot.sensing.ekf import RobotEKF
from rockbot_ros.conversions import ball_odometry, pose_to_array, robot_odometry, stamp_to_seconds


class StateEstimator(Node):
    def __init__(self):
        super().__init__("state_estimator")

        self.declare_parameter("robot_name", "")
        self.declare_parameter("tag_position_noise", 0.01)
        self.declare_parameter("tag_heading_noise", 0.05)
        self.declare_parameter("ball_position_noise", 0.01)
        self.declare_parameter("ball_friction", 0.5)

        robot_name = self.get_parameter("robot_name").value.strip("/")
        prefix = f"/{robot_name}" if robot_name else ""
        self.tag_position_noise = self.get_parameter("tag_position_noise").value
        self.tag_heading_noise = self.get_parameter("tag_heading_noise").value
        self.ball_position_noise = self.get_parameter("ball_position_noise").value
        self.ball_friction = self.get_parameter("ball_friction").value
        self.reset_filters()

        self.create_subscription(Odometry, f"{prefix}/odom", self.odom_callback, qos_profile_sensor_data)
        self.create_subscription(Imu, f"{prefix}/imu", self.imu_callback, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, "/field/robot_pose", self.tag_callback, 10)
        self.create_subscription(PointStamped, "/field/ball", self.ball_callback, 10)
        self.create_subscription(Int32, "/referee/trial", self.trial_callback, 10)
        self.robot_pub = self.create_publisher(Odometry, "/state/robot", 10)
        self.ball_pub = self.create_publisher(Odometry, "/state/ball", 10)
        self.timer = self.create_timer(CONTROL_DT, self.publish_state)

        self.get_logger().info(f"state estimator: odometry on {prefix}/odom and {prefix}/imu")

    def reset_filters(self):
        self.ekf = RobotEKF(position_noise=self.tag_position_noise, heading_noise=self.tag_heading_noise)
        self.ball = BallFilter(friction=self.ball_friction, position_noise=self.ball_position_noise)
        self.odom_time = None
        self.speed = 0.0
        self.yaw_rate = None
        self.ball_time = None
        self.trial = None

    def trial_callback(self, msg):
        if self.trial is not None and msg.data != self.trial:
            self.reset_filters()
            self.get_logger().info(f"trial {msg.data}: filters reset")
        self.trial = msg.data

    def imu_callback(self, msg):
        self.yaw_rate = msg.angular_velocity.z

    def odom_callback(self, msg):
        # time steps come from the robot's own stamps, which may run on the Pi's clock
        time = stamp_to_seconds(msg.header.stamp)
        self.speed = msg.twist.twist.linear.x
        # the gyro is better than the wheels at rotation, which slip when the robot turns
        yaw_rate = msg.twist.twist.angular.z if self.yaw_rate is None else self.yaw_rate
        if self.odom_time is not None:
            self.ekf.predict(self.speed, yaw_rate, time - self.odom_time)
        self.odom_time = time

    def tag_callback(self, msg):
        self.ekf.update(pose_to_array(msg.pose))

    def ball_callback(self, msg):
        time = stamp_to_seconds(msg.header.stamp)
        if self.ball_time is not None:
            self.ball.predict(time - self.ball_time)
        self.ball.update([msg.point.x, msg.point.y])
        self.ball_time = time

    def publish_state(self):
        if not self.ekf.initialized or not self.ball.initialized:
            return
        now = self.get_clock().now()
        time = now.nanoseconds * 1e-9
        stamp = now.to_msg()
        # the ball goes out first: a new robot state is what triggers the planner
        horizon = max(time - self.ball_time, 0.0)
        position = self.ball.predicted_position(horizon)
        velocity = self.ball.predicted_velocity(horizon)
        self.ball_pub.publish(ball_odometry(stamp, position, velocity))
        yaw_rate = 0.0 if self.yaw_rate is None else self.yaw_rate
        self.robot_pub.publish(robot_odometry(stamp, self.ekf.pose, (self.speed, yaw_rate)))


def main(args=None):
    rclpy.init(args=args)
    node = StateEstimator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
