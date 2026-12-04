from dataclasses import replace

import numpy as np

from rockbot_core.field import FieldState
from rockbot_core.types import Scan


class Forward:
    name = "test"

    def reset(self, seed=None):
        pass

    def plan(self, state):
        return np.array([state.robot + [i * 0.025, 0, 0] for i in range(1, 9)])


def state(t=10):
    return FieldState(t, np.array([-0.5, 0, 0]), np.zeros(2), np.zeros(2), np.zeros(2))


def test_simulation_requires_scan_and_uses_deployment_stopping():
    from rockbot_core.runner import Pilot

    p = Pilot(Forward())
    command, _ = p.act(state(), Scan(10, ()))
    assert command[0] > 0
    command, _ = p.act(state(10.05), None)
    assert command == (0, 0)
    command, _ = p.act(replace(state(10.1), ball_observed_stamp=9.0), Scan(10.1, ()))
    assert command == (0, 0)


def test_simulation_reports_rejection_and_fallback():
    from rockbot_core.runner import Pilot

    class Bad(Forward):
        def plan(self, state):
            return np.ones((8, 3)) * 99

    p = Pilot(Bad())
    p.act(state(), Scan(10, ()))
    assert p.fallbacks == p.plans == 1
    assert p.last_rejection


def test_headless_kickoff_scores_with_deployed_controller_and_estimator():
    import pytest

    pytest.importorskip("mujoco")
    from rockbot_core.planners.scripted import ScriptedPlanner
    from rockbot_core.runner import run_episode
    from rockbot_core.sim.world import World

    world = World("kickoff", 0, cameras=())
    try:
        result = run_episode(world, ScriptedPlanner(), max_time=30)
    finally:
        world.close()
    assert result["success"], result
    assert 0 < result["score_time"] < 30
    assert 0 <= result["fallbacks"] < result["plans"]
