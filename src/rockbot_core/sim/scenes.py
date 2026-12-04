"""Pick the starting positions for each scene. The same seed always gives the same start.

A scene file in scenes/ places the ball first, then the defender if there is one, then the robot. Each is placed either inside a box or relative to something already placed:

    x: [low, high]  y: [low, high]  flip_y: true       a box; flip_y mirrors it onto either side of the field
    near: ball | goal  along: goal_to_ball | ball_to_goal  distance: [low, high]  spread: [low, high]
                                                       meters along that direction, rotated by degrees of spread

The robot and the defender face the goal, the ball, away from the ball or any direction, plus some random turn in degrees:

    face: goal | ball | away_from_ball | any  noise: [low, high]

If a sample falls inside the wall margin or puts two objects too close together, it is drawn again.
"""

import zlib
from pathlib import Path

import numpy as np
import yaml

from rockbot_core.field import FIELD_LENGTH, FIELD_WIDTH, GOAL_CENTER, wrap_angle

SCENE_DIRECTORY = Path(__file__).resolve().parent / "scenes"
SCENE_ORDER = ("kickoff", "facing_away", "wrong_side", "defender", "corner")
WALL_MARGIN = {"robot": 0.15, "ball": 0.07, "defender": 0.12}
SEPARATION = {"robot_ball": 0.25, "robot_defender": 0.40, "ball_defender": 0.30}
TRIES = 1000


def list_scenes():
    names = {path.stem for path in SCENE_DIRECTORY.glob("*.yaml")}
    ordered = [name for name in SCENE_ORDER if name in names]
    return ordered + sorted(names - set(ordered))


def load_scene(name):
    path = SCENE_DIRECTORY / f"{name}.yaml"
    if not path.exists():
        raise ValueError(f"unknown scene {name!r}; scenes: {', '.join(list_scenes())}")
    return yaml.safe_load(path.read_text())


def uniform(rng, bounds):
    return rng.uniform(bounds[0], bounds[1])


def heading_of(vector):
    return np.arctan2(vector[1], vector[0])


def place(spec, anchors, rng):
    if "near" in spec:
        goal_to_ball = anchors["ball"] - GOAL_CENTER
        direction = goal_to_ball if spec["along"] == "goal_to_ball" else -goal_to_ball
        angle = heading_of(direction) + np.radians(uniform(rng, spec.get("spread", [0, 0])))
        distance = uniform(rng, spec["distance"])
        return anchors[spec["near"]] + distance * np.array([np.cos(angle), np.sin(angle)])
    position = np.array([uniform(rng, spec["x"]), uniform(rng, spec["y"])])
    if spec.get("flip_y") and rng.random() < 0.5:
        position[1] = -position[1]
    return position


def face(spec, position, ball, rng):
    target = spec.get("face", "any")
    if target == "any":
        heading = rng.uniform(-np.pi, np.pi)
    elif target == "goal":
        heading = heading_of(GOAL_CENTER - position)
    elif target == "ball":
        heading = heading_of(ball - position)
    elif target == "away_from_ball":
        heading = heading_of(position - ball)
    else:
        raise ValueError(f"unknown face {target!r}")
    return wrap_angle(heading + np.radians(uniform(rng, spec.get("noise", [0, 0]))))


def inside(position, margin):
    return (
        abs(position[0]) <= FIELD_LENGTH / 2 - margin
        and abs(position[1]) <= FIELD_WIDTH / 2 - margin
    )


def distance(first, second):
    return np.hypot(first[0] - second[0], first[1] - second[1])


def valid(robot, ball, defender, margin, separation):
    if not inside(robot, margin["robot"]) or not inside(ball, margin["ball"]):
        return False
    if distance(robot, ball) < separation["robot_ball"]:
        return False
    if defender is None:
        return True
    return (
        inside(defender, margin["defender"])
        and distance(robot, defender) >= separation["robot_defender"]
        and distance(ball, defender) >= separation["ball_defender"]
    )


def sample_scene(name, seed):
    """Return the start for this scene and seed as {"robot": (x, y, theta), "ball": (x, y), "defender": (x, y, theta) or None}."""
    config = load_scene(name)
    margin = {**WALL_MARGIN, **config.get("wall_margin", {})}
    separation = {**SEPARATION, **config.get("separation", {})}
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    for _ in range(TRIES):
        anchors = {"goal": GOAL_CENTER}
        ball = place(config["ball"], anchors, rng)
        anchors["ball"] = ball
        defender = None
        if "defender" in config:
            position = place(config["defender"], anchors, rng)
            defender = np.array([*position, face(config["defender"], position, ball, rng)])
        position = place(config["robot"], anchors, rng)
        robot = np.array([*position, face(config["robot"], position, ball, rng)])
        if valid(robot, ball, defender, margin, separation):
            return {"robot": robot, "ball": ball, "defender": defender}
    raise RuntimeError(f"scene {name!r} found no valid start in {TRIES} tries")
