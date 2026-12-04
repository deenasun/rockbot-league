import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from std_msgs.msg import Int32

from rockbot.field import CONTROL_DT
from rockbot.motion.kanayama import KanayamaTracker
from rockbot_ros.conversions import path_to_waypoints, pose_to_array, stamp_to_seconds

STATE_TIMEOUT = 0.5


class TrackerNode(Node):
    def __init__(self):
        super().__init__("tracker_node")

        self.declare_parameter("robot_name", "")
        robot_name = self.get_parameter("robot_name").value.strip("/")
        prefix = f"/{robot_name}" if robot_name else ""

        self.tracker = KanayamaTracker()
        self.robot = None
        self.robot_time = None
        self.trial = None

        self.create_subscription(Path, "/plan_checked", self.plan_callback, 10)
        self.create_subscription(Odometry, "/state/robot", self.robot_callback, 10)
        self.create_subscription(Int32, "/referee/trial", self.trial_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, f"{prefix}/cmd_vel", 10)
        self.timer = self.create_timer(CONTROL_DT, self.control_loop)

        self.get_logger().info(f"tracker: Kanayama gains k_x={self.tracker.k_x} k_y={self.tracker.k_y} "
                               f"k_theta={self.tracker.k_theta}, commands on {prefix}/cmd_vel")

    def robot_callback(self, msg):
        self.robot = msg
        self.robot_time = self.get_clock().now()

    def plan_callback(self, msg):
        if self.robot is None or len(msg.poses) == 0:
            return
        # the chunk starts where the robot was when it was planned, at the plan's stamp
        self.tracker.set_chunk(pose_to_array(self.robot.pose.pose), path_to_waypoints(msg),
                               stamp_to_seconds(msg.header.stamp))

    def trial_callback(self, msg):
        if self.trial is not None and msg.data != self.trial:
            self.tracker = KanayamaTracker()
            self.cmd_pub.publish(Twist())
        self.trial = msg.data

    def control_loop(self):
        if self.robot is None:
            return
        age = (self.get_clock().now() - self.robot_time).nanoseconds * 1e-9
        if age > STATE_TIMEOUT:
            self.get_logger().warn("no fresh robot state, stopping", throttle_duration_sec=2.0)
            self.cmd_pub.publish(Twist())
            return
        linear, angular = self.tracker.command(pose_to_array(self.robot.pose.pose),
                                               stamp_to_seconds(self.robot.header.stamp))
        cmd = Twist()
        cmd.linear.x = float(linear)
        cmd.angular.z = float(angular)
        self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = TrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    # leave the robot stopped, not driving the last command
    node.cmd_pub.publish(Twist())
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
