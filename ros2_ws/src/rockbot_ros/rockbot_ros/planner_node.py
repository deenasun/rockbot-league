import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from std_msgs.msg import Empty, Int32

from rockbot.field import CONTROL_DT, PLAN_DT
from rockbot_ros.conversions import field_state, stamp_to_seconds, waypoints_to_path

DEFENDER_TIMEOUT = 1.0


def make_planner(name, checkpoint, seed):
    # imported here so the scripted planner runs without torch
    if name == "scripted":
        from rockbot.planners.scripted import ScriptedPlanner
        planner = ScriptedPlanner()
    elif name in ("flow", "mse"):
        from rockbot.planners.flow import FlowPlanner
        planner = FlowPlanner(checkpoint)
    else:
        raise ValueError(f"unknown planner {name}; use scripted, flow or mse")
    planner.reset(seed)
    return planner


class PlannerNode(Node):
    def __init__(self):
        super().__init__("planner_node")

        self.declare_parameter("planner", "scripted")
        self.declare_parameter("checkpoint", "")
        self.declare_parameter("seed", 0)
        name = self.get_parameter("planner").value
        checkpoint = self.get_parameter("checkpoint").value
        self.planner = make_planner(name, checkpoint, self.get_parameter("seed").value)

        self.robot = None
        self.ball = None
        self.defender = None
        self.defender_time = None
        self.state = None
        self.stamp = None
        self.plan_time = None
        self.plans = 0
        self.trial = None

        self.create_subscription(Odometry, "/state/robot", self.robot_callback, 10)
        self.create_subscription(Odometry, "/state/ball", self.ball_callback, 10)
        self.create_subscription(PoseStamped, "/field/defender_pose", self.defender_callback, 10)
        self.create_subscription(Empty, "/replan", self.replan_callback, 10)
        self.create_subscription(Int32, "/referee/trial", self.trial_callback, 10)
        self.plan_pub = self.create_publisher(Path, "/plan", 10)

        source = "" if name == "scripted" else f" from {checkpoint}"
        self.get_logger().info(f"planner: {self.planner.name}{source}")

    def ball_callback(self, msg):
        self.ball = msg

    def defender_callback(self, msg):
        self.defender = msg
        self.defender_time = self.get_clock().now()

    def trial_callback(self, msg):
        if self.trial is not None and msg.data != self.trial:
            self.planner.reset(self.get_parameter("seed").value)
            self.plan_time = None
            self.state = None
            self.ball = None
            self.get_logger().info(f"trial {msg.data}: planner reset")
        self.trial = msg.data

    def robot_callback(self, msg):
        self.robot = msg
        # plan every PLAN_DT of state time, the way Pilot does, so a plan always comes right after a fresh state
        state_time = stamp_to_seconds(msg.header.stamp)
        due = (self.plan_time is None or state_time < self.plan_time
               or state_time - self.plan_time >= PLAN_DT - CONTROL_DT / 2)
        if due and self.ball is not None:
            self.plan()

    def defender_now(self):
        if self.defender is None:
            return None
        age = (self.get_clock().now() - self.defender_time).nanoseconds * 1e-9
        return self.defender if age < DEFENDER_TIMEOUT else None

    def plan(self):
        self.stamp = self.robot.header.stamp
        self.state = field_state(self.robot, self.ball, self.defender_now())
        self.plan_time = self.state.time
        self.publish_plan()

    def replan_callback(self, msg):
        """The feasibility node cut the last chunk: one more try from the same state, as Pilot does."""
        if self.state is not None:
            self.publish_plan()

    def publish_plan(self):
        start = time.perf_counter()
        waypoints = self.planner.plan(self.state)
        latency = time.perf_counter() - start
        self.plan_pub.publish(waypoints_to_path(self.stamp, waypoints))
        self.plans += 1
        if latency > PLAN_DT:
            self.get_logger().warn(f"planning took {latency:.3f} s", throttle_duration_sec=5.0)


def main(args=None):
    rclpy.init(args=args)
    node = PlannerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
