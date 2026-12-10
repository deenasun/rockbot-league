import math

import numpy as np

from rockbot_core.learning.obstacles import ObstacleMemory, blocked, lane_blocked, push_angle
from rockbot_core.types import Limits, Pose2D, Trajectory

GOAL = ((0.965, -0.277), (0.961, 0.279))
LIMITS = Limits(robot_radius=0.13, margin=0.01)


def line(start, step):
    return Trajectory(0.0, start, tuple(Pose2D(start.x + step * i, start.y, start.theta) for i in range(1, 9)))


def bottle(x, y):
    """Points around a 7 cm bottle, as the LiDAR would see them."""
    return np.array([(x + 0.035 * math.cos(a), y + 0.035 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)])


def test_a_plan_through_a_bottle_is_blocked_and_one_away_from_it_is_not():
    robot = Pose2D(0.0, 0.0, 0.0)
    points = bottle(0.4, 0.0)
    assert blocked(line(robot, 0.04), points, LIMITS)
    assert not blocked(line(robot, -0.02), points, LIMITS)
    assert not blocked(line(robot, 0.04), np.empty((0, 2)), LIMITS)


def test_a_robot_beside_a_bottle_may_still_drive_away():
    robot = Pose2D(0.0, 0.0, math.pi)
    assert not blocked(line(robot, 0.02), bottle(-0.12, 0.0), LIMITS)  # driving away from a bottle 12 cm behind it
    assert blocked(line(robot, -0.02), bottle(-0.12, 0.0), LIMITS)


def test_a_bottle_in_the_balls_way_turns_the_push_aside():
    ball = (0.2, 0.0)
    points = bottle(0.45, 0.0)
    assert lane_blocked(ball, GOAL, points, LIMITS)
    angle = push_angle(ball, GOAL, points, LIMITS)
    assert angle is not None and abs(angle) > math.radians(20)
    assert not lane_blocked(ball, GOAL, bottle(0.45, 0.5), LIMITS)


def test_a_ball_pinned_against_a_bottle_is_rolled_out_sideways():
    ball = (0.2, 0.0)
    angle = push_angle(ball, GOAL, bottle(0.41, 0.0), LIMITS)  # 21 cm between centers: too close to go past it on either side
    assert angle is not None and math.radians(60) < abs(angle) < math.radians(120)


def test_memory_drops_the_walls_and_old_points():
    memory = ObstacleMemory()
    robot = Pose2D(0.0, 0.0, 0.0)
    memory.add(((0.3, 0.0), (0.0, 0.9)), robot, 10.0, GOAL, Limits())  # a bottle ahead, and a point past the side wall
    assert np.allclose(memory.current(10.2), [(0.3, 0.0)])
    assert len(memory.current(11.5)) == 0


torch_needed = __import__("pytest").mark.skipif(__import__("importlib").util.find_spec("torch") is None, reason="needs torch")


def plain_planner(tmp_path, monkeypatch):
    """The flow planner as plain mode runs it, with its sampled plans replaced by a straight push."""
    import torch

    from rockbot_core.learning.data import Normalizer
    from rockbot_core.learning.features import ACTION_NAMES, STATE_NAMES
    from rockbot_core.learning.flow import FlowPlanner
    from rockbot_core.learning.model import build_policy

    model = build_policy("flow", state_dim=12, action_dim=4, chunk_size=8, hidden_dims=(16, 16), time_dim=8)
    norm = Normalizer(np.zeros(12), np.ones(12), np.zeros((8, 4)), np.ones((8, 4)))
    torch.save({"model": model.state_dict(), "policy_type": "flow", "state_dim": 12, "action_dim": 4, "chunk_size": 8, "hidden_dims": [16, 16],
                "time_dim": 8, "normalizer": norm.to_dict(), "relative_waypoints": True, "state_names": STATE_NAMES, "action_names": ACTION_NAMES,
                "flow_num_steps": 2, "step": 0, "config": {}}, tmp_path / "placeholder.pt")
    lab = Limits(robot_radius=0.13, margin=0.01, plan_speed_tolerance=0.35, max_lateral_step=0.04, ball_prediction_timeout=8.0, robot_prediction_timeout=2.0)
    planner = FlowPlanner(tmp_path / "placeholder.pt", lab, steps=2, finish=True, governor=False, realign=False, dribble=False, extras=False, no_away=True)

    def straight(state):
        r = state.robot
        return np.array([[[r.x + 0.12 * 0.25 * k * math.cos(r.theta), r.y + 0.12 * 0.25 * k * math.sin(r.theta), r.theta] for k in range(1, 9)]])

    monkeypatch.setattr(planner, "_sample_candidates", straight)
    return planner, lab


@torch_needed
def test_a_bottle_in_the_balls_way_hands_the_robot_to_the_detour(tmp_path, monkeypatch):
    from rockbot_core.types import State

    planner, lab = plain_planner(tmp_path, monkeypatch)
    robot = Pose2D(-0.35, 0.0, 0.0)
    state = State(10.0, robot, (-0.15, 0.0), (0.0, 0.0), GOAL)
    assert planner.plan(state).planner == "flow"  # nothing on the field: the flow model drives
    planner.see(bottle(0.25, 0.0) - (robot.x, robot.y), robot, 10.0, GOAL)  # straight ahead, 40 cm past the ball
    plan = planner.plan(State(10.2, robot, (-0.15, 0.0), (0.0, 0.0), GOAL))
    assert plan.planner.startswith("detour")
    assert not blocked(plan, bottle(0.25, 0.0), lab)
