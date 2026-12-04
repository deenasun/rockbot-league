"""planner_node with each planner it can load: the plan's shape and stamps, and the retry when feasibility cuts."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests" / "fake_ros"), str(ROOT / "ros2_ws" / "src" / "rockbot_ros")]

import rclpy  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from nav_msgs.msg import Path as PathMessage  # noqa: E402
from rclpy.node import Node  # noqa: E402

from rockbot.field import CHUNK_SIZE, WAYPOINT_DT  # noqa: E402
from rockbot_ros.conversions import path_to_waypoints, stamp_to_seconds  # noqa: E402
from rockbot_ros.feasibility_node import FeasibilityNode  # noqa: E402
from rockbot_ros.planner_node import PlannerNode  # noqa: E402
from rockbot_ros.sim_node import SimNode  # noqa: E402
from rockbot_ros.tracker_node import TrackerNode  # noqa: E402


class Recorder(Node):
    def __init__(self):
        super().__init__("recorder")
        self.plans, self.checked, self.commands = [], [], []
        self.create_subscription(PathMessage, "/plan", self.plans.append, 10)
        self.create_subscription(PathMessage, "/plan_checked", self.checked.append, 10)
        self.create_subscription(Twist, "/cmd_vel", self.commands.append, 10)


def run_planner(planner, checkpoint="", scene="kickoff", seconds=3.0):
    rclpy.init()
    graph = rclpy.get_graph()
    graph.parameter_overrides = {
        "sim_node": {"scene": scene, "seed": 0, "noise": False, "overhead_rate": 0.0, "onboard_rate": 0.0},
        "planner_node": {"planner": planner, "checkpoint": checkpoint, "seed": 0, "use_sim_time": True},
        "feasibility_node": {"use_sim_time": True},
        "tracker_node": {"use_sim_time": True},
    }
    sim = SimNode()
    planner_node = PlannerNode()
    FeasibilityNode()
    TrackerNode()
    recorder = Recorder()
    graph.run_until(seconds)
    sim.world.close()
    rclpy.shutdown()
    return planner_node, recorder


def check_plans(recorder, seconds):
    # a chunk the feasibility node cuts is planned twice from the same state, so count the states planned from
    cycles = len({stamp_to_seconds(plan.header.stamp) for plan in recorder.plans})
    assert cycles >= int(seconds / 0.2) - 1
    for plan in recorder.plans:
        assert len(plan.poses) == CHUNK_SIZE and plan.header.frame_id == "field"
        start = stamp_to_seconds(plan.header.stamp)
        stamps = np.array([stamp_to_seconds(pose.header.stamp) for pose in plan.poses])
        assert np.allclose(stamps - start, WAYPOINT_DT * np.arange(1, CHUNK_SIZE + 1), atol=1e-6)
        assert np.all(np.isfinite(path_to_waypoints(plan)))
    assert len(recorder.checked) >= cycles - 1
    assert len(recorder.commands) >= int(seconds / 0.05) - 2


def test_scripted_planner_plans_every_two_tenths():
    planner_node, recorder = run_planner("scripted")
    check_plans(recorder, 3.0)
    starts = [stamp_to_seconds(plan.header.stamp) for plan in recorder.plans]
    assert np.allclose(np.diff(starts), 0.2, atol=1e-6)
    assert any(abs(command.linear.x) > 0.01 for command in recorder.commands)


@pytest.mark.parametrize("policy_type", ["flow", "mse"])
def test_learned_planner_loads_a_checkpoint(policy_type, tmp_path):
    torch = pytest.importorskip("torch")
    from rockbot.learning.data import Normalizer
    from rockbot.learning.features import ACTION_DIM, STATE_DIM
    from rockbot.learning.model import build_policy
    from rockbot.learning.train import TrainConfig, make_checkpoint

    config = TrainConfig(policy_type=policy_type, hidden_dims=(32, 32))
    policy = build_policy(policy_type, state_dim=STATE_DIM, action_dim=ACTION_DIM, chunk_size=CHUNK_SIZE,
                          hidden_dims=config.hidden_dims, time_dim=config.time_dim)
    rng = np.random.default_rng(0)
    normalizer = Normalizer.from_data(rng.normal(size=(64, STATE_DIM)).astype(np.float32),
                                      0.1 * rng.normal(size=(64, CHUNK_SIZE, ACTION_DIM)).astype(np.float32))
    torch.save(make_checkpoint(policy, normalizer, config, 1), tmp_path / "step_000001.pt")
    planner_node, recorder = run_planner(policy_type, checkpoint=str(tmp_path))
    assert planner_node.planner.name == policy_type
    check_plans(recorder, 3.0)


def test_cut_chunk_gets_one_retry():
    rclpy.init()
    graph = rclpy.get_graph()
    graph.parameter_overrides = {
        "sim_node": {"scene": "kickoff", "seed": 0, "noise": False, "overhead_rate": 0.0, "onboard_rate": 0.0},
        "planner_node": {"use_sim_time": True},
        "feasibility_node": {"use_sim_time": True},
    }
    sim = SimNode()
    planner_node = PlannerNode()
    feasibility = FeasibilityNode()
    recorder = Recorder()
    calls = []

    def too_fast(state):
        calls.append(state.time)
        # a chunk that leaves at 1 m/s: the first segment already breaks the Burger's speed limit
        heading = state.robot[2]
        steps = np.arange(1, CHUNK_SIZE + 1)[:, None]
        return np.column_stack([state.robot[:2] + steps * 0.25 * np.array([np.cos(heading), np.sin(heading)]),
                                np.full(CHUNK_SIZE, heading)])

    planner_node.planner.plan = too_fast
    graph.run_until(0.06)
    sim.world.close()
    rclpy.shutdown()
    assert len(calls) == 2 and calls[0] == calls[1]
    assert feasibility.cuts == 1 and len(recorder.plans) == 2 and len(recorder.checked) == 1
    held = path_to_waypoints(recorder.checked[0])
    assert np.allclose(held, held[0])
