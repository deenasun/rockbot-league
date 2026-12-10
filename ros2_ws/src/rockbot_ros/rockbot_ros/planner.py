import time

from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rockbot_interfaces.msg import GameState, TimedTrajectory
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from rockbot_core.control import fresh
from rockbot_core.lidar import scan_points
from rockbot_core.planning import GeometricPlanner

from .common import ConfiguredNode, run
from .conversions import plan_to_msg, planar_transform, seconds, state_from_msg


class PlannerNode(ConfiguredNode):
    def __init__(self):
        super().__init__("planner")
        kind = self.declare_parameter("planner_kind", "geometric").value
        checkpoint = self.declare_parameter("checkpoint", "").value
        steps = self.declare_parameter("flow_steps", 10).value
        hold_noise = self.declare_parameter("hold_noise", False).value
        candidates = self.declare_parameter("flow_candidates", 16).value
        recover = self.declare_parameter("stuck_recovery", True).value
        finish = self.declare_parameter("finish_push", True).value
        governor = self.declare_parameter("steady_speed", True).value
        clearing = self.declare_parameter("side_margin", False).value
        realign = self.declare_parameter("realign", True).value
        approach = self.declare_parameter("geometric_approach", False).value
        corner = self.declare_parameter("corner_push", False).value
        dribble = self.declare_parameter("dribble", True).value
        plain = self.declare_parameter("plain", False).value
        no_away = self.declare_parameter("no_push_away", True).value  # kept in plain mode too: it is the one rule Jai asked for by name
        if plain:
            # the flow model as it scored on Dec 6: best of N with the post back-off, plus the finish push at the mouth
            # the finish push stays: without it the flow model brakes with the ball at the goal's edge, its expert's habit (Dec 9, IMG_1127)
            governor = clearing = realign = approach = corner = dribble = False
        if kind == "flow":
            import torch

            from rockbot_core.learning.flow import FlowPlanner

            torch.set_num_threads(1)
            self.planner = FlowPlanner(
                checkpoint,
                self.limits,
                steps,
                ball_radius=self.cfg["ball"]["radius"],
                hold_noise=hold_noise,
                candidates=candidates,
                recover=recover,
                finish=finish,
                governor=governor,
                clearing=clearing,
                realign=realign,
                approach=approach,
                corner=corner,
                dribble=dribble,
                extras=not plain,
                no_away=no_away,
            )
        elif kind == "geometric":
            self.planner = GeometricPlanner(self.limits, ball_radius=self.cfg["ball"]["radius"])
        else:
            raise ValueError("planner_kind must be geometric or flow")
        self.state = None
        self.pub = self.create_publisher(TimedTrajectory, "trajectory", 1)
        self.status = self.create_publisher(String, "planner_status", 1)
        self.create_subscription(GameState, "state", self.on_state, 1)
        if self.declare_parameter("see_obstacles", False).value and hasattr(self.planner, "see"):
            # the same scan the navigator stops for, so the planner can plan around it (see rockbot_core.learning.obstacles)
            # off by default: on Lemon any LiDAR return inside the field (a foot, a hand placing the ball) would hand the robot to the detour, and most runs have nothing on the field
            self.base_frame = self.declare_parameter("base_frame", "base_link").value
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)
        self.create_timer(0.2, self.tick)

    def on_state(self, msg):
        self.state = state_from_msg(msg)

    def on_scan(self, msg):
        s = self.state
        if s is None or not s.valid or not s.finite():
            return
        try:
            transform = self.tf_buffer.lookup_transform(
                self.base_frame, msg.header.frame_id, Time.from_msg(msg.header.stamp)
            )
            points, valid = scan_points(
                msg.ranges,
                msg.angle_min,
                msg.angle_increment,
                msg.range_min,
                msg.range_max,
                planar_transform(transform.transform),
            )
        except (TransformException, ValueError):
            return
        if valid:
            self.planner.see(points, s.robot, seconds(msg.header.stamp), s.goal)

    def tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        s = self.state
        if (
            s is None
            or not s.valid
            or not s.finite()
            or not fresh(s.stamp, now, self.limits.state_timeout)
            or not fresh(s.robot_observed_stamp, now, self.limits.robot_prediction_timeout)
            or not fresh(s.ball_observed_stamp, now, self.limits.ball_prediction_timeout)
        ):
            self.status.publish(String(data="waiting for fresh valid state"))
            return
        start = time.perf_counter()
        try:
            plan = self.planner.plan(s)
            elapsed = time.perf_counter() - start
            self.pub.publish(plan_to_msg(plan))
            rejection = getattr(self.planner, "last_rejection", "")
            # what the front camera saw that the push model did not expect, such as the ball slipping out of the V (see FlowPlanner._front_check)
            front = getattr(self.planner, "front_note", "")
            self.status.publish(
                String(
                    data=f"{plan.planner}; {elapsed * 1000:.1f} ms; {rejection}; "
                    f"fallbacks={getattr(self.planner, 'fallbacks', 0)}/"
                    f"{getattr(self.planner, 'plans', 0)}"
                    + (f"; front: {front}" if front else "")
                )
            )
            if elapsed > 0.2:
                self.get_logger().warning("planner exceeded 200 ms budget")
        except (ValueError, RuntimeError) as exc:
            self.status.publish(String(data=f"planning failed: {exc}"))


def main(args=None):
    run(PlannerNode, args)
