import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kinematic_world import SCENES, KinematicWorld

from rockbot_core.field import CHUNK_SIZE, MAX_ANGULAR, MAX_LINEAR, WAYPOINT_DT, wrap_angle
from rockbot_core.planners.scripted import ScriptedPlanner
from rockbot_core.runner import run_episode


def test_plan_returns_a_feasible_chunk():
    world = KinematicWorld()
    planner = ScriptedPlanner()
    for scene in SCENES:
        for seed in range(5):
            state = world.reset(scene=scene, seed=seed)
            planner.reset(seed)
            chunk = planner.plan(state)
            assert chunk.shape == (CHUNK_SIZE, 3)
            assert np.all(np.isfinite(chunk))
            poses = np.vstack([state.robot[None], chunk])
            speeds = np.hypot(*np.diff(poses[:, :2], axis=0).T) / WAYPOINT_DT
            turn_rates = np.abs(wrap_angle(np.diff(poses[:, 2]))) / WAYPOINT_DT
            assert speeds.max() <= MAX_LINEAR + 1e-9
            assert turn_rates.max() <= MAX_ANGULAR + 1e-9


def test_expert_scores_from_mixed_starts():
    world = KinematicWorld()
    scored = 0
    for scene in SCENES:
        for seed in range(20):
            world.reset(scene=scene, seed=seed)
            scored += run_episode(world, ScriptedPlanner())["success"]
    assert scored >= 95


def test_wrong_side_splits_left_and_right():
    world = KinematicWorld(scene="wrong_side")
    planner = ScriptedPlanner()
    sides = []
    for seed in range(100):
        state = world.reset(seed=seed)
        planner.reset(seed)
        planner.plan(state)
        sides.append(planner.side)
    assert None not in sides
    assert 35 <= sides.count("left") <= 65


def test_side_holds_for_the_episode():
    world = KinematicWorld(scene="wrong_side")
    for seed in range(10):
        world.reset(seed=seed)
        planner = ScriptedPlanner()
        seen = []
        result = run_episode(
            world,
            planner,
            on_step=lambda world, state, command, waypoints: seen.append(planner.side),  # noqa: B023
        )
        assert result["success"]
        assert len({side for side in seen if side is not None}) == 1


def test_seed_gives_variety_and_repeats():
    first, second, again = ScriptedPlanner(1), ScriptedPlanner(2), ScriptedPlanner(1)
    assert (first.cruise, first.approach) != (second.cruise, second.approach)
    assert (first.cruise, first.approach, first.circle_coin) == (
        again.cruise,
        again.approach,
        again.circle_coin,
    )
    assert 0.15 <= first.cruise <= 0.20 and 0.22 <= first.approach <= 0.30
