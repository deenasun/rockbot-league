import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty

from rockbot.field import CHUNK_SIZE, inside_field
from rockbot.motion.feasibility import check_chunk
from rockbot_ros.conversions import path_to_waypoints, pose_to_array, waypoints_to_path

DEFENDER_TIMEOUT = 1.0


def scan_to_field(scan, pose, lidar_x):
    """LiDAR returns as field-frame points, for a scanner lidar_x ahead of the wheel axle (negative is behind)."""
    ranges = np.array(scan.ranges, dtype=np.float64)
    angles = scan.angle_min + scan.angle_increment * np.arange(len(ranges))
    valid = np.isfinite(ranges) & (ranges > scan.range_min) & (ranges < scan.range_max)
    x = lidar_x + ranges[valid] * np.cos(angles[valid])
    y = ranges[valid] * np.sin(angles[valid])
    cos, sin = np.cos(pose[2]), np.sin(pose[2])
    points = np.stack([pose[0] + cos * x - sin * y, pose[1] + sin * x + cos * y], axis=1)
    # the walls are checked on their own, so keep only what stands on the field
    return points[[inside_field(point) for point in points]].reshape(-1, 2)


class FeasibilityNode(Node):
    def __init__(self):
        super().__init__("feasibility_node")

        self.declare_parameter("robot_name", "")
        self.declare_parameter("use_scan", True)
        self.declare_parameter("lidar_x", -0.032)   # the Burger's base_scan sits 3.2 cm behind the wheel axle

        robot_name = self.get_parameter("robot_name").value.strip("/")
        prefix = f"/{robot_name}" if robot_name else ""
        self.use_scan = self.get_parameter("use_scan").value
        self.lidar_x = self.get_parameter("lidar_x").value

        self.robot = None
        self.defender = None
        self.defender_time = None
        self.scan_points = None
        self.plan_stamp = None
        self.best_cut = CHUNK_SIZE
        self.cuts = 0

        self.create_subscription(Path, "/plan", self.plan_callback, 10)
        self.create_subscription(Odometry, "/state/robot", self.robot_callback, 10)
        self.create_subscription(PoseStamped, "/field/defender_pose", self.defender_callback, 10)
        self.create_subscription(LaserScan, f"{prefix}/scan", self.scan_callback, qos_profile_sensor_data)
        self.checked_pub = self.create_publisher(Path, "/plan_checked", 10)
        self.replan_pub = self.create_publisher(Empty, "/replan", 10)

        self.get_logger().info(f"feasibility: lidar {'on ' + prefix + '/scan' if self.use_scan else 'off'}")

    def robot_callback(self, msg):
        self.robot = msg

    def defender_callback(self, msg):
        self.defender = msg
        self.defender_time = self.get_clock().now()

    def scan_callback(self, msg):
        if self.use_scan and self.robot is not None:
            self.scan_points = scan_to_field(msg, pose_to_array(self.robot.pose.pose), self.lidar_x)

    def defender_now(self):
        if self.defender is None:
            return None
        age = (self.get_clock().now() - self.defender_time).nanoseconds * 1e-9
        return pose_to_array(self.defender.pose) if age < DEFENDER_TIMEOUT else None

    def plan_callback(self, msg):
        if self.robot is None:
            return
        start = pose_to_array(self.robot.pose.pose)
        points = self.scan_points if self.use_scan else None
        checked, cut = check_chunk(start, path_to_waypoints(msg), self.defender_now(), points)
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if stamp != self.plan_stamp:
            # a new chunk: pass it on, and if it was cut, ask the planner for one more try
            self.plan_stamp = stamp
            self.best_cut = cut
            self.checked_pub.publish(waypoints_to_path(msg.header.stamp, checked))
            if cut < CHUNK_SIZE:
                self.cuts += 1
                self.get_logger().info(f"chunk cut at waypoint {cut}", throttle_duration_sec=1.0)
                self.replan_pub.publish(Empty())
        elif cut > self.best_cut:
            # the retry from the same state got further, so it replaces the first try
            self.best_cut = cut
            self.checked_pub.publish(waypoints_to_path(msg.header.stamp, checked))


def main(args=None):
    rclpy.init(args=args)
    node = FeasibilityNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
