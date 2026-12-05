"""Save every checkpoint's sampled plans for a few fixed starts as JSON, so a web page can draw them with a slider over training steps.

uv run python -m rockbot_core.learning.samples runs/flow-v1 [runs/mse-v1 ...]

Writes runs/<run>/samples.json. It covers two starts: the symmetric wrong-side start and the defender showcase start. For each it records the robot, ball, defender and goal, and for every checkpoint the sampled plans in field coordinates (x, y, theta) plus how many went left, right or into the ball. Every checkpoint uses the same noise seed.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rockbot_core.field import (
    BALL_RADIUS,
    FIELD_LENGTH,
    FIELD_WIDTH,
    GOAL_CENTER,
    GOAL_DEPTH,
    GOAL_WIDTH,
    ROBOT_RADIUS,
    to_ball_goal_frame,
)
from rockbot_core.learning.evaluation import EVAL_SEED, chunk_side, make_world, symmetric_start
from rockbot_core.learning.features import has_defender
from rockbot_core.planners.flow import FlowSampler


def fixed_starts():
    """Return the starts to sample, as (name, scene, seed, state): the symmetric wrong-side start, plus the defender showcase start if the simulation is available."""
    starts = [("symmetric wrong_side", None, None, symmetric_start())]
    world = make_world()
    if world is not None:
        starts.append(
            (
                "defender showcase",
                "defender",
                EVAL_SEED,
                world.reset(scene="defender", seed=EVAL_SEED),
            )
        )
    return starts


def run_samples(run, starts, count=32, seed=EVAL_SEED):
    checkpoints = sorted((Path(run) / "checkpoints").glob("step_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"no checkpoints in {run}")
    planners = [FlowSampler(path) for path in checkpoints]
    entries = []
    for name, scene, start_seed, state in starts:
        robot_in_frame = to_ball_goal_frame(np.asarray(state.robot)[:2], state.ball)
        steps = []
        for path, planner in zip(checkpoints, planners):
            planner.reset(seed=seed)
            samples = planner.plan_samples(state, count)
            sides = {"left": 0, "right": 0, "through": 0}
            for chunk in samples:
                sides[chunk_side(robot_in_frame, to_ball_goal_frame(chunk[:, :2], state.ball))] += 1
            steps.append(
                {
                    "step": int(path.stem.split("_")[1]),
                    "sides": sides,
                    "samples": samples.round(4).tolist(),
                }
            )
        entries.append(
            {
                "name": name,
                "scene": scene,
                "seed": start_seed,
                "robot": np.round(state.robot, 4).tolist(),
                "ball": np.round(state.ball, 4).tolist(),
                "defender": np.round(state.defender, 4).tolist()
                if has_defender(state.defender)
                else None,
                "checkpoints": steps,
            }
        )
    return {
        "run": Path(run).name,
        "policy_type": planners[0].name,
        "num_steps": planners[0].num_steps,
        "count": count,
        "noise_seed": seed,
        "field": {"length": FIELD_LENGTH, "width": FIELD_WIDTH},
        "goal": {"center": GOAL_CENTER.tolist(), "width": GOAL_WIDTH, "depth": GOAL_DEPTH},
        "robot_radius": ROBOT_RADIUS,
        "ball_radius": BALL_RADIUS,
        "samples_format": "samples[k][i] is waypoint i of chunk k as x, y, theta in the field frame",
        "starts": entries,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Write runs/<run>/samples.json for every run given."
    )
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--count", type=int, default=32)
    arguments = parser.parse_args()
    starts = fixed_starts()
    for run in arguments.runs:
        samples = run_samples(run, starts, arguments.count)
        path = Path(run) / "samples.json"
        path.write_text(json.dumps(samples) + "\n")
        last = {entry["name"]: entry["checkpoints"][-1]["sides"] for entry in samples["starts"]}
        print(f"{path}: {len(samples['starts'][0]['checkpoints'])} checkpoints, last {last}")


if __name__ == "__main__":
    main()
