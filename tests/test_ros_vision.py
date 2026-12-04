"""The vision chain on the world's own overhead renders: field_tracker alone on still frames, then sim_node with
use_vision, field_tracker, state_estimator and the planning nodes together on the fake executor."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests" / "fake_ros"), str(ROOT / "ros2_ws" / "src" / "rockbot_ros")]

import rclpy  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.node import Node  # noqa: E402

from rockbot.field import EPISODE_TIME, POST_GOAL_TIME, wrap_angle  # noqa: E402
from rockbot.sensing import field_tracker  # noqa: E402
from rockbot.sim.world import World  # noqa: E402
from rockbot_ros.conversions import pose_to_array, stamp_to_seconds  # noqa: E402
from rockbot_ros.feasibility_node import FeasibilityNode  # noqa: E402
from rockbot_ros.field_tracker import FieldTracker  # noqa: E402
from rockbot_ros.planner_node import PlannerNode  # noqa: E402
from rockbot_ros.referee_node import RefereeNode  # noqa: E402
from rockbot_ros.sim_node import SimNode  # noqa: E402
from rockbot_ros.state_estimator import StateEstimator  # noqa: E402
from rockbot_ros.tracker_node import TrackerNode  # noqa: E402

WIDTH, HEIGHT = 960, 720


def overhead_errors(world):
    fovy = world.model.cam_fovy[world.model.camera("overhead").id]
    camera_matrix = field_tracker.camera_matrix_from_fov(WIDTH, HEIGHT, fovy)
    result = field_tracker.locate(world.render("overhead", WIDTH, HEIGHT, overlay=False), camera_matrix)
    truth = world.state()
    errors = {"robot": np.hypot(*(result["robot"][:2] - truth.robot[:2])),
              "heading": abs(wrap_angle(result["robot"][2] - truth.robot[2])),
              "ball": np.hypot(*(result["ball"] - truth.ball))}
    if truth.defender is not None:
        errors["defender"] = np.hypot(*(result["defender"][:2] - truth.defender[:2]))
    return errors


@pytest.mark.parametrize("scene", ["kickoff", "facing_away", "wrong_side", "defender", "corner"])
def test_field_tracker_on_world_renders(scene):
    world = World(scene=scene, seed=0, cameras=("overhead",))
    rows = []
    for seed in (0, 1):
        world.reset(seed=seed)
        rows.append(overhead_errors(world))
        for _ in range(20):
            world.step(0.15, 0.6)
        rows.append(overhead_errors(world))
    world.close()
    worst = {key: max(row[key] for row in rows if key in row) for key in rows[0]}
    defender = f", defender {100 * worst['defender']:.2f} cm" if "defender" in worst else ""
    print(f"{scene}: worst robot {100 * worst['robot']:.2f} cm, heading {np.degrees(worst['heading']):.2f} deg, "
          f"ball {100 * worst['ball']:.2f} cm{defender}")
    assert worst["robot"] < 0.005
    assert worst["heading"] < np.radians(3.0)
    assert worst["ball"] < 0.01
    if "defender" in worst:
        assert worst["defender"] < 0.005


class Probe(Node):
    """Compares /state/robot and /state/ball with the world's true state at the same stamp."""

    def __init__(self, world):
        super().__init__("probe")
        self.world = world
        self.robot, self.heading, self.ball = [], [], []
        self.create_subscription(Odometry, "/state/robot", self.robot_callback, 10)
        self.create_subscription(Odometry, "/state/ball", self.ball_callback, 10)

    def current(self, msg):
        return abs(stamp_to_seconds(msg.header.stamp) - self.world.time) < 1e-6

    def robot_callback(self, msg):
        if self.current(msg):
            truth = self.world.state().robot
            pose = pose_to_array(msg.pose.pose)
            self.robot.append(np.hypot(*(pose[:2] - truth[:2])))
            self.heading.append(abs(wrap_angle(pose[2] - truth[2])))

    def ball_callback(self, msg):
        if self.current(msg):
            truth = self.world.state().ball
            self.ball.append(np.hypot(msg.pose.pose.position.x - truth[0], msg.pose.pose.position.y - truth[1]))


def vision_episode(drop_fraction=0.0):
    """kickoff seed 0 with the overhead image as the only source of /field; drop_fraction of the frames are lost."""
    rclpy.init()
    graph = rclpy.get_graph()
    graph.parameter_overrides = {
        "sim_node": {"scene": "kickoff", "seed": 0, "use_vision": True, "overhead_rate": 10.0, "onboard_rate": 0.0,
                     "overhead_width": WIDTH, "overhead_height": HEIGHT},
        "field_tracker": {"use_sim_time": True},
        "state_estimator": {"use_sim_time": True},
        "planner_node": {"planner": "scripted", "seed": 0, "use_sim_time": True},
        "feasibility_node": {"use_sim_time": True},
        "tracker_node": {"use_sim_time": True},
        "referee_node": {"use_sim_time": True},
    }
    sim = SimNode()
    tracker = FieldTracker()
    StateEstimator()
    PlannerNode()
    FeasibilityNode()
    TrackerNode()
    referee = RefereeNode()
    probe = Probe(sim.world)
    if drop_fraction > 0:
        rng = np.random.default_rng(0)
        image_callback = tracker.image_callback

        def lossy(msg):
            if rng.random() >= drop_fraction:
                image_callback(msg)

        for subscription in graph.subscriptions["/overhead/image_raw"]:
            subscription.callback = lossy
    graph.run_until(EPISODE_TIME + POST_GOAL_TIME + 1.0, stop=lambda: referee.outcome is not None)
    rms = {name: np.sqrt(np.mean(np.square(values)))
           for name, values in (("robot", probe.robot), ("heading", probe.heading), ("ball", probe.ball))}
    print(f"vision kickoff 0, {drop_fraction:.0%} of frames dropped: goal in {referee.goal_time} s, "
          f"{tracker.frames} frames used, state rms robot {100 * rms['robot']:.2f} cm, "
          f"heading {np.degrees(rms['heading']):.2f} deg, ball {100 * rms['ball']:.2f} cm")
    sim.world.close()
    rclpy.shutdown()
    return referee, tracker, rms


def test_vision_chain_scores():
    referee, tracker, rms = vision_episode()
    assert referee.outcome == "goal"
    assert tracker.robot_frames == tracker.frames and tracker.ball_frames == tracker.frames
    assert rms["robot"] < 0.01 and rms["heading"] < np.radians(2.0) and rms["ball"] < 0.015


def test_vision_chain_survives_dropped_frames():
    referee, tracker, rms = vision_episode(drop_fraction=0.8)
    assert referee.outcome == "goal"
    assert rms["robot"] < 0.02 and rms["heading"] < np.radians(3.0) and rms["ball"] < 0.03
