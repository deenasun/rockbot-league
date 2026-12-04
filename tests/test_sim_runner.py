import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kinematic_world import KinematicWorld

from rockbot_core.field import CHUNK_SIZE, CONTROL_DT, PLAN_DT, POST_GOAL_TIME, WAYPOINT_DT
from rockbot_core.planners.interface import Planner, hold_position
from rockbot_core.planners.scripted import ScriptedPlanner
from rockbot_core.runner import Pilot, run_episode
from rockbot_core.types import Scan


class StraightPlanner(Planner):
    """Plan straight ahead at 0.15 m/s, even into a wall, and count how many times it is called."""

    name = "straight"

    def reset(self, seed=None):
        super().reset(seed)
        self.calls = 0

    def plan(self, state):
        self.calls += 1
        x, y, theta = state.robot
        steps = 0.15 * WAYPOINT_DT * np.arange(1, CHUNK_SIZE + 1)
        return np.stack(
            [x + steps * np.cos(theta), y + steps * np.sin(theta), np.full(CHUNK_SIZE, theta)],
            axis=1,
        )


class HoldPlanner(Planner):
    name = "hold"

    def plan(self, state):
        return hold_position(state)


def test_result_has_its_keys():
    world = KinematicWorld(scene="kickoff", seed=3)
    steps = []
    result = run_episode(
        world, ScriptedPlanner(), on_step=lambda *arguments: steps.append(arguments)
    )
    for key in (
        "success",
        "score_time",
        "duration",
        "steps",
        "path_length",
        "planner",
        "side",
        "plans",
        "fallbacks",
        "fallback_fraction",
        "last_rejection",
    ):
        assert key in result
    assert result["success"] and result["planner"] == "scripted"
    assert result["steps"] == len(steps)
    assert result["plans"] == pytest.approx(result["steps"] * CONTROL_DT / PLAN_DT, abs=1)
    assert 0.5 < result["path_length"] < 10.0
    world_after, _state, command, waypoints = steps[-1]
    assert world_after is world and len(command) == 2 and np.shape(waypoints) == (CHUNK_SIZE, 3)


def test_recording_runs_on_after_the_goal():
    world = KinematicWorld(scene="kickoff", seed=5)
    result = run_episode(world, ScriptedPlanner())
    assert result["success"]
    assert result["duration"] == pytest.approx(
        result["score_time"] + POST_GOAL_TIME, abs=CONTROL_DT + 1e-6
    )


def test_episode_stops_at_max_time():
    world = KinematicWorld(scene="kickoff", seed=0)
    result = run_episode(world, HoldPlanner(), max_time=3.0)
    assert not result["success"] and result["score_time"] is None
    assert result["duration"] == pytest.approx(3.0, abs=1e-6)
    assert result["path_length"] < 0.01


def test_pilot_replans_every_plan_dt():
    world = KinematicWorld(scene="kickoff", seed=0)
    planner = StraightPlanner()
    pilot = Pilot(planner)
    pilot.reset()
    state = world.state()
    for _ in range(40):
        command, _ = pilot.act(state, Scan(state.time, ()))
        state = world.step(*command)
    assert planner.calls == pilot.plans == round(40 * CONTROL_DT / PLAN_DT)


def test_pilot_falls_back_where_validation_rejects():
    world = KinematicWorld(scene="kickoff", seed=0)
    state = world.state()
    state.robot = np.array([0.0, 0.55, np.pi / 2])
    pilot = Pilot(StraightPlanner())
    pilot.reset()
    pilot.act(state, Scan(state.time, ()))
    assert pilot.plans == pilot.fallbacks == 1 and "footprint" in pilot.last_rejection
    assert pilot.trajectory.planner != "straight"


def test_scripted_expert_scores_in_mujoco():
    world_module = pytest.importorskip("rockbot_core.sim.world")
    world = world_module.World(scene="wrong_side", seed=1, cameras=())
    result = run_episode(world, ScriptedPlanner())
    world.close()
    assert result["success"] and result["side"] in ("left", "right") and result["fallbacks"] == 0
