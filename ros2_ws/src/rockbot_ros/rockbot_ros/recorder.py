import uuid
from datetime import datetime, timezone
from pathlib import Path

from geometry_msgs.msg import Twist
from rockbot_interfaces.msg import GameState
from std_srvs.srv import SetBool, Trigger

from rockbot_core.control import fresh
from rockbot_core.dataset import EpisodeCapture, EpisodeWriter
from rockbot_core.types import Command

from .common import ConfiguredNode, run
from .conversions import state_from_msg


def demonstration_source(source, enable_motion, planner_kind):
    """Return who drives the recorded attempts: the planner when motion is enabled, otherwise a person."""
    if source == "auto":
        source = planner_kind if enable_motion else "teleop"
    if source not in ("teleop", "geometric", "flow"):
        raise ValueError("demonstration_source must be auto, teleop, geometric or flow")
    if enable_motion and source != planner_kind:
        raise ValueError(f"the {planner_kind} planner drives when motion is enabled, not {source}")
    return source


class RecorderNode(ConfiguredNode):
    def __init__(self):
        super().__init__("recorder")
        self.output = Path(self.declare_parameter("output_dir", "data/episodes").value).expanduser()
        self.robot_name = self.declare_parameter("robot_name", "unassigned").value
        self.source = demonstration_source(
            self.declare_parameter("demonstration_source", "auto").value,
            self.declare_parameter("enable_motion", False).value,
            self.declare_parameter("planner_kind", "geometric").value,
        )
        self.state, self.command, self.command_stamp = None, Command(), None
        self.writer = None
        self.capture = None
        self.create_subscription(GameState, "state", self.on_state, 1)
        self.create_subscription(Twist, "cmd_vel", self.on_command, 10)
        self.create_service(Trigger, "recorder/start", self.start_episode)
        self.create_service(SetBool, "recorder/finish", self.finish_episode)
        self.create_service(Trigger, "recorder/abort", self.abort_episode)
        self.create_timer(0.1, self.tick)

    def on_state(self, msg):
        self.state = state_from_msg(msg)
        if self.capture is not None:
            try:
                self.capture.observe(self.state, self.command, self.command_stamp)
            except ValueError as exc:
                self.get_logger().error(f"recording stopped: {exc}")
                self._finish("aborted")

    def on_command(self, msg):
        self.command = Command(msg.linear.x, msg.angular.z)
        # Twist messages carry no timestamp, so record the time this node received it. This is not a sensor time.
        self.command_stamp = self.get_clock().now().nanoseconds * 1e-9

    def start_episode(self, request, response):
        if self.writer is not None:
            response.success, response.message = False, "an episode is already recording"
            return response
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        path = self.output / f"{name}.jsonl"
        self.writer = EpisodeWriter(
            path,
            {
                "robot_name": self.robot_name,
                "synthetic": False,
                "demonstration_source": self.source,
                "field_width": self.limits.field_width,
                "field_height": self.limits.field_height,
                "config": self.cfg,
                "command_time_source": "local receipt of unstamped Twist",
            },
        )
        self.capture = EpisodeCapture(self.writer)
        response.success, response.message = True, str(path)
        return response

    def finish_episode(self, request, response):
        response.success = self.writer is not None
        response.message = self._finish("success" if request.data else "failure")
        return response

    def abort_episode(self, request, response):
        response.success = self.writer is not None
        response.message = self._finish("aborted")
        return response

    def _finish(self, outcome):
        if self.writer is None:
            return "no active episode"
        self.writer.finish(outcome)
        self.writer.close()
        self.writer = None
        self.capture = None
        return f"episode finished: {outcome}"

    def tick(self):
        if self.writer is None or self.state is None:
            return
        if self.writer.last_stamp is not None and self.state.stamp == self.writer.last_stamp:
            return  # No new camera frame since the last row: don't save the old state again under a new time.
        now = self.get_clock().now().nanoseconds * 1e-9
        if not fresh(self.state.stamp, now, self.limits.state_timeout):
            return
        try:
            self.capture.sample(self.command, self.command_stamp)
        except ValueError as exc:
            self.get_logger().error(f"recording stopped: {exc}")
            self._finish("aborted")

    def stop(self):
        self._finish("aborted")


def main(args=None):
    run(RecorderNode, args)
