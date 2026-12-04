import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Bool, Int32, String
from std_srvs.srv import Trigger

from rockbot.field import EPISODE_TIME, POST_GOAL_TIME, goal_scored
from rockbot_ros.conversions import stamp_to_seconds

STATUS_PERIOD = 0.1


class RefereeNode(Node):
    def __init__(self):
        super().__init__("referee_node")

        self.declare_parameter("episode_time", EPISODE_TIME)
        self.declare_parameter("post_goal_time", POST_GOAL_TIME)
        self.declare_parameter("reset_sim", False)   # true in the sim: a trial reset also resets the world
        self.episode_time = self.get_parameter("episode_time").value
        self.post_goal_time = self.get_parameter("post_goal_time").value

        self.trial = 1
        self.results = []
        self.reset_time = 0.0
        self.start_trial()

        self.create_subscription(Odometry, "/state/ball", self.ball_callback, 10)
        self.goal_pub = self.create_publisher(Bool, "/referee/goal", 10)
        self.status_pub = self.create_publisher(String, "/referee/status", 10)
        self.trial_pub = self.create_publisher(Int32, "/referee/trial", 10)
        self.create_service(Trigger, "/referee/reset", self.reset_callback)
        self.sim_client = None
        if self.get_parameter("reset_sim").value:
            self.sim_client = self.create_client(Trigger, "/sim/reset")
        self.timer = self.create_timer(STATUS_PERIOD, self.publish_status)

        self.get_logger().info(f"referee: {self.episode_time:.0f} s trials, call /referee/reset for the next one")

    def start_trial(self):
        self.start_time = None
        self.elapsed = 0.0
        self.goal_time = None
        self.outcome = None

    def ball_callback(self, msg):
        time = stamp_to_seconds(msg.header.stamp)
        # states stamped before the last reset belong to the trial that just ended
        if time < self.reset_time or self.outcome is not None:
            return
        if self.start_time is None:
            self.start_time = time
        self.elapsed = time - self.start_time
        if self.goal_time is None and goal_scored((msg.pose.pose.position.x, msg.pose.pose.position.y)):
            self.goal_time = self.elapsed
        if self.goal_time is not None and self.elapsed >= self.goal_time + self.post_goal_time - 1e-6:
            self.finish("goal")
        elif self.goal_time is None and self.elapsed >= self.episode_time - 1e-6:
            self.finish("no goal")

    def finish(self, outcome):
        self.outcome = outcome
        self.results.append((self.trial, outcome, self.goal_time))
        if outcome == "goal":
            line = f"trial {self.trial}: goal in {self.goal_time:.2f} s"
        else:
            line = f"trial {self.trial}: {outcome} after {self.elapsed:.2f} s"
        goals = sum(1 for result in self.results if result[1] == "goal")
        self.get_logger().info(f"{line} ({goals}/{len(self.results)} scored)")

    def reset_callback(self, request, response):
        if self.outcome is None and self.start_time is not None:
            self.finish("stopped")
        if self.sim_client is not None:
            if not self.sim_client.service_is_ready():
                response.success = False
                response.message = "no /sim/reset service"
                return response
            self.sim_client.call_async(Trigger.Request())
        self.trial += 1
        self.reset_time = self.get_clock().now().nanoseconds * 1e-9
        self.start_trial()
        self.publish_status()
        response.success = True
        response.message = f"trial {self.trial}"
        return response

    def status(self):
        if self.start_time is None:
            return f"trial {self.trial} waiting for the ball"
        if self.outcome == "goal" or self.goal_time is not None:
            return f"trial {self.trial} goal in {self.goal_time:.2f} s"
        if self.outcome is not None:
            return f"trial {self.trial} {self.outcome} after {self.elapsed:.2f} s"
        return f"trial {self.trial} running {self.elapsed:.1f} s"

    def publish_status(self):
        trial = Int32()
        trial.data = self.trial
        self.trial_pub.publish(trial)
        goal = Bool()
        goal.data = self.goal_time is not None
        self.goal_pub.publish(goal)
        status = String()
        status.data = self.status()
        self.status_pub.publish(status)


def main(args=None):
    rclpy.init(args=args)
    node = RefereeNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
