"""Generate fake raw episodes in the recorder's format, so the learning code can be tested without MuJoCo.

uv run python -m rockbot_core.data.synthetic --out data/raw/synthetic --episodes-per-scene 20

A simple expert drives to a point behind the ball and pushes it into the goal, steering with pure pursuit (always heading for a point a little way along the path). In wrong_side starts, the robot is between the ball and the goal, so it first goes around the ball on a randomly chosen side. That gives the demonstrations two distinct ways to solve the same start, which is the kind of data the flow model is meant to handle.

There is no physics here, only geometry. While pushed, the ball rides on the front of the robot, and when released it rolls to a stop. No videos are written, so meta.json lists no cameras.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import tyro

from rockbot_core.field import (
    BALL_RADIUS,
    CHUNK_SIZE,
    CONTROL_DT,
    FIELD_LENGTH,
    FIELD_WIDTH,
    GOAL_CENTER,
    GOAL_DEPTH,
    PHYSICS_DT,
    POST_GOAL_TIME,
    ROBOT_RADIUS,
    WAYPOINT_DT,
    WHEEL_RADIUS,
    WHEEL_SEPARATION,
    goal_scored,
    wrap_angle,
)

SCENES = ["kickoff", "wrong_side", "defender"]
CONTACT = ROBOT_RADIUS + BALL_RADIUS
CIRCLE_RADIUS = 0.28
APPROACH = 0.30
SPEED = 0.2
MAX_TIME = 30.0
GIVE_UP_TIME = 12.0
FAILURE_RATE = 0.15
SCAN_RANGE = 3.5


def unit(vector):
    return vector / np.linalg.norm(vector)


def sample_start(scene, rng):
    ball = np.array([rng.uniform(-0.3, 0.25), rng.uniform(-0.35, 0.35)])
    direction = unit(GOAL_CENTER - ball)
    normal = np.array([-direction[1], direction[0]])
    if scene == "wrong_side":
        position = ball + rng.uniform(0.22, 0.4) * direction + rng.uniform(-0.05, 0.05) * normal
    else:
        position = ball - rng.uniform(0.4, 0.6) * direction + rng.uniform(-0.25, 0.25) * normal
    position = np.clip(position, [-0.85, -0.6], [0.85, 0.6])
    robot = np.array([position[0], position[1], rng.uniform(-np.pi, np.pi)])
    defender = None
    if scene == "defender":
        defender = np.array([0.7, rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.5), np.pi])
    return robot, ball, defender


def expert_path(robot, ball, side):
    """Build the expert's path: around the ball on the given side if the robot starts in front of it, then to a point behind the ball, then into the goal."""
    direction = unit(GOAL_CENTER - ball)
    heading = np.arctan2(direction[1], direction[0])
    points = []
    if side is not None:
        start = wrap_angle(np.arctan2(robot[1] - ball[1], robot[0] - ball[0]) - heading)
        end = np.pi if side == "left" else -np.pi
        for angle in np.linspace(start, end, 24):
            points.append(
                ball + CIRCLE_RADIUS * np.array([np.cos(heading + angle), np.sin(heading + angle)])
            )
    points.append(ball - APPROACH * direction)
    points.append(GOAL_CENTER + 0.1 * direction)
    return np.array(points)


def pursuit_command(robot, target):
    offset = target - robot[:2]
    error = wrap_angle(np.arctan2(offset[1], offset[0]) - robot[2])
    angular = float(np.clip(3.0 * error, -2.0, 2.0))
    linear = SPEED * max(np.cos(error), 0.0) if abs(error) < 0.8 else 0.0
    return linear, angular


def wall_scan(robot):
    """Fake a LiDAR scan: the distance to the field walls every 1 degree, counterclockwise from the robot's heading."""
    angles = robot[2] + np.radians(np.arange(360))
    cos, sin = np.cos(angles), np.sin(angles)
    with np.errstate(divide="ignore"):
        along_x = np.where(
            cos > 0, (FIELD_LENGTH / 2 - robot[0]) / cos, (-FIELD_LENGTH / 2 - robot[0]) / cos
        )
        along_y = np.where(
            sin > 0, (FIELD_WIDTH / 2 - robot[1]) / sin, (-FIELD_WIDTH / 2 - robot[1]) / sin
        )
    ranges = np.minimum(np.abs(along_x), np.abs(along_y))
    return np.minimum(ranges, SCAN_RANGE).astype(np.float16)


def simulate(scene, rng):
    robot, ball, defender = sample_start(scene, rng)
    side = str(rng.choice(["left", "right"])) if scene == "wrong_side" else None
    gives_up = rng.random() < FAILURE_RATE
    path = expert_path(robot, ball, side)
    initial = {
        "robot": robot.tolist(),
        "ball": ball.tolist(),
        "defender": None if defender is None else defender.tolist(),
    }

    rows = {
        key: [] for key in ("time", "robot", "robot_velocity", "ball", "ball_velocity", "command")
    }
    target_index = 0
    velocity = (0.0, 0.0)
    ball_velocity = np.zeros(2)
    scored_index = None
    step = 0
    while True:
        time = step * CONTROL_DT
        if scored_index is None and goal_scored(ball):
            scored_index = step
        done = (
            scored_index is not None and time >= scored_index * CONTROL_DT + POST_GOAL_TIME - 1e-9
        )
        done = done or time >= (GIVE_UP_TIME if gives_up else MAX_TIME)

        if done or scored_index is not None:
            command = (0.0, 0.0)
        else:
            while (
                target_index < len(path) - 1
                and np.linalg.norm(path[target_index] - robot[:2]) < 0.1
            ):
                target_index += 1
            if gives_up and target_index == len(path) - 1:
                command = (0.0, 0.0)
            else:
                command = pursuit_command(robot, path[target_index])

        rows["time"].append(time)
        rows["robot"].append(robot.copy())
        rows["robot_velocity"].append(velocity)
        rows["ball"].append(ball.copy())
        rows["ball_velocity"].append(ball_velocity.copy())
        rows["command"].append(command)
        if done:
            break

        linear, angular = command
        robot = robot + CONTROL_DT * np.array(
            [linear * np.cos(robot[2]), linear * np.sin(robot[2]), angular]
        )
        robot[2] = wrap_angle(robot[2])
        velocity = command

        offset = ball - robot[:2]
        facing = np.dot(unit(offset), [np.cos(robot[2]), np.sin(robot[2])]) > 0.5
        if np.linalg.norm(offset) < CONTACT and facing and linear > 0:
            pushed = robot[:2] + CONTACT * np.array([np.cos(robot[2]), np.sin(robot[2])])
            ball_velocity = (pushed - ball) / CONTROL_DT
            ball = pushed
        else:
            ball = ball + CONTROL_DT * ball_velocity
            ball_velocity = 0.9 * ball_velocity
            ball[0] = min(ball[0], FIELD_LENGTH / 2 + GOAL_DEPTH - BALL_RADIUS)
        step += 1

    arrays = {key: np.array(value, dtype=np.float64) for key, value in rows.items()}
    arrays["command"][-1] = 0.0
    return arrays, initial, defender, side, scored_index


def episode_arrays(arrays, defender):
    """Build the per-row arrays that the recorder saves in states.npz."""
    count = len(arrays["time"])
    robot, command = arrays["robot"], arrays["command"]
    offset = round(WAYPOINT_DT / CONTROL_DT)
    future = np.minimum(
        np.arange(count)[:, None] + offset * np.arange(1, CHUNK_SIZE + 1)[None, :], count - 1
    )

    linear, angular = arrays["robot_velocity"][:, 0], arrays["robot_velocity"][:, 1]
    acceleration = np.gradient(linear, CONTROL_DT) if count > 1 else np.zeros(count)
    left = np.cumsum(
        (command[:, 0] - command[:, 1] * WHEEL_SEPARATION / 2) / WHEEL_RADIUS * CONTROL_DT
    )
    right = np.cumsum(
        (command[:, 0] + command[:, 1] * WHEEL_SEPARATION / 2) / WHEEL_RADIUS * CONTROL_DT
    )
    wheel_positions = np.stack(
        [np.concatenate([[0.0], left[:-1]]), np.concatenate([[0.0], right[:-1]])], axis=1
    )

    return {
        "time": arrays["time"],
        "robot": robot,
        "robot_velocity": arrays["robot_velocity"],
        "ball": arrays["ball"],
        "ball_velocity": arrays["ball_velocity"],
        "defender": np.full((count, 3), np.nan)
        if defender is None
        else np.repeat(defender[None], count, axis=0),
        "command": command,
        "plan": robot[future],
        "odom": robot + np.cumsum(np.full((count, 3), 1e-4), axis=0),
        "imu": np.stack([angular, acceleration, linear * angular], axis=1),
        "wheel_positions": wheel_positions,
        "scan": np.stack([wall_scan(pose) for pose in robot]),
    }


def write_episode(folder, scene, seed, collection="synthetic"):
    rng = np.random.default_rng([seed, SCENES.index(scene)])
    simulated, initial, defender, side, scored_index = simulate(scene, rng)
    arrays = episode_arrays(simulated, defender)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "states.npz", **arrays)

    success = scored_index is not None
    meta = {
        "scene": scene,
        "seed": seed,
        "collection": collection,
        "planner": "synthetic",
        "success": success,
        "score_time": float(arrays["time"][scored_index]) if success else None,
        "scored_index": scored_index,
        "duration": float(arrays["time"][-1]),
        "control_dt": CONTROL_DT,
        "physics_dt": PHYSICS_DT,
        "fps": round(1 / CONTROL_DT),
        "cameras": [],
        "video_size": [320, 240],
        "initial": initial,
        "side": side,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    every = slice(None, None, 2)
    trajectory = {
        "time": arrays["time"][every].round(3).tolist(),
        "robot": arrays["robot"][every].round(4).tolist(),
        "ball": arrays["ball"][every].round(4).tolist(),
        "defender": None if defender is None else arrays["defender"][every].round(4).tolist(),
        "command": arrays["command"][every].round(4).tolist(),
    }
    (folder / "trajectory.json").write_text(json.dumps(trajectory) + "\n")
    return meta


def write_collection(root, episodes_per_scene=20, scenes=SCENES, first_seed=0):
    root = Path(root)
    metas = []
    for scene in scenes:
        for seed in range(first_seed, first_seed + episodes_per_scene):
            metas.append(
                write_episode(
                    root / scene / f"episode_{seed:04d}", scene, seed, collection=root.name
                )
            )
    return metas


@dataclass
class SyntheticConfig:
    # The collection folder to write.
    out: Path = Path("data/raw/synthetic")
    # Number of episodes for each scene: kickoff, wrong_side and defender.
    episodes_per_scene: int = 20
    # Random seed of each scene's first episode.
    first_seed: int = 0


def main():
    config = tyro.cli(SyntheticConfig)
    metas = write_collection(config.out, config.episodes_per_scene, first_seed=config.first_seed)
    successes = sum(meta["success"] for meta in metas)
    print(f"wrote {len(metas)} episodes to {config.out}, {successes} scored")


if __name__ == "__main__":
    main()
