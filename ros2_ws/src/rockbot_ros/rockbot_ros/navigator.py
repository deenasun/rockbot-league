import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.clock import Clock, ClockType
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rockbot_interfaces.msg import GameState, TimedTrajectory
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from std_srvs.srv import SetBool
from tf2_ros import Buffer, TransformException, TransformListener

from rockbot_core.control import Navigator
from rockbot_core.lidar import scan_points
from rockbot_core.types import Command, Scan

from .common import ConfiguredNode, run
from .conversions import plan_from_msg, planar_transform, seconds, state_from_msg, twist


class NavigatorNode(ConfiguredNode):
    def __init__(self):
        super().__init__("navigator")
        self.enabled = self.declare_parameter("enable_motion", False).value
        self.base_frame = self.declare_parameter("base_frame", "base_link").value
        # with see_obstacles, a robot already too close to something may still back away from it (off by default, as on lemon-scores-dec9)
        self.navigator = Navigator(self.limits, escape=self.declare_parameter("see_obstacles", False).value)
        self.state = self.plan = self.scan = None
        self.state_arrival = self.scan_arrival = self.plan_arrival = 0.0
        self.estop = False
        # When motion is disabled, don't create the cmd_vel publisher. Sending zero speeds would fight a person driving by teleop.
        self.command_pub = self.create_publisher(Twist, "cmd_vel", 1) if self.enabled else None
        self.candidate_pub = self.create_publisher(Twist, "candidate_cmd_vel", 1)
        self.status_pub = self.create_publisher(String, "navigation_status", 1)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(GameState, "state", self.on_state, 1)
        self.create_subscription(TimedTrajectory, "trajectory", self.on_plan, 1)
        self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)
        self.create_service(SetBool, "emergency_stop", self.on_estop)
        self.steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(self.limits.control_dt, self.tick, clock=self.steady_clock)
        self.get_logger().info(f"hardware command output enabled: {self.enabled}")

    def on_state(self, msg):
        new = state_from_msg(msg)
        if not self.navigator.accept_timestamp("state", new.stamp):
            self.state = None
            self.stop()
            return
        if self.state is None or new.stamp > self.state.stamp:
            self.state_arrival = time.monotonic()
        self.state = new

    def on_plan(self, msg):
        new = plan_from_msg(msg)
        if not self.navigator.accept_timestamp("plan", new.stamp):
            self.plan = None
            self.stop()
            return
        self.plan, self.plan_arrival = new, time.monotonic()

    def on_scan(self, msg):
        timestamp = seconds(msg.header.stamp)
        if not self.navigator.accept_timestamp("scan", timestamp):
            self.scan = None
            self.stop()
            return
        try:
            transform = self.tf_buffer.lookup_transform(
                self.base_frame, msg.header.frame_id, Time.from_msg(msg.header.stamp)
            )
            offset = planar_transform(transform.transform)
            points, valid = scan_points(
                msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max, offset
            )
            scan = Scan(timestamp, points, valid)
        except (TransformException, ValueError) as exc:
            scan = Scan(timestamp, (), False)
            self.get_logger().warning(f"scan rejected: {exc}", throttle_duration_sec=2.0)
        if self.scan is None or timestamp > self.scan.stamp:
            self.scan_arrival = time.monotonic()
        self.scan = scan

    def on_estop(self, request, response):
        self.estop = request.data
        if self.estop:
            self.stop()
        response.success = True
        response.message = "emergency stop latched" if self.estop else "emergency stop cleared"
        return response

    def tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        wall = time.monotonic()
        missing = (
            wall - self.state_arrival > self.limits.state_timeout
            or wall - self.scan_arrival > self.limits.scan_timeout
            or wall - self.plan_arrival > self.limits.plan_timeout
        )
        command = self.navigator.step(
            self.state, self.plan, self.scan, now, estop=self.estop or missing
        )
        reason = "wall-clock input watchdog" if missing else command.reason
        self.candidate_pub.publish(twist(command))
        if self.command_pub is not None:
            self.command_pub.publish(twist(command))
        self.status_pub.publish(
            String(data=reason or ("tracking" if self.enabled else "preview only"))
        )

    def stop(self):
        if self.command_pub is not None and rclpy.ok():
            self.command_pub.publish(twist(Command()))


def main(args=None):
    run(NavigatorNode, args)
