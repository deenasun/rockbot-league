"""Record robot episodes to versioned files and cut them into training windows."""

import json
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

import numpy as np

from .field import to_field_state
from .learning.features import state_to_features, waypoints_to_action
from .types import Pose2D, State


def state_from_dict(data):
    d = dict(data)
    d["robot"] = Pose2D(**d["robot"])
    if d.get("robot_observed_pose") is not None:
        d["robot_observed_pose"] = Pose2D(**d["robot_observed_pose"])
    for key in ("defender", "front_ball"):
        if d.get(key) is not None:
            d[key] = tuple(d[key])
    if "robot_velocity" in d:
        d["robot_velocity"] = tuple(d["robot_velocity"])
    for key in ("ball", "ball_velocity"):
        d[key] = tuple(d[key])
    d["goal"] = tuple(map(tuple, d["goal"]))
    return State(**d)


class EpisodeWriter:
    def __init__(self, path, metadata):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("x")
        self.last_stamp = None
        self.finished = False
        self._write({"type": "metadata", "schema_version": 2, **metadata})

    def _write(self, data):
        self.file.write(json.dumps(data, allow_nan=False) + "\n")
        self.file.flush()

    def append(self, state, command, command_stamp=None):
        if self.finished:
            raise ValueError("episode is finished")
        if self.last_stamp is not None and state.stamp <= self.last_stamp:
            raise ValueError("episode timestamps must increase")
        self._write(
            {
                "type": "sample",
                "state": asdict(state),
                "command": asdict(command),
                "command_stamp": command_stamp,
            }
        )
        self.last_stamp = state.stamp

    def finish(self, outcome):
        if outcome not in ("success", "failure", "aborted", "unknown") or self.finished:
            raise ValueError("invalid or repeated episode outcome")
        self._write({"type": "outcome", "outcome": outcome})
        self.finished = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.file.close()

    def close(self):
        self.file.close()


class EpisodeCapture:
    """Decide which observations to save.

    Valid observations are saved only when `sample` is called, which thins them out. Invalid ones are saved right away, so even a short dropout shows up in the recording.
    """

    def __init__(self, writer):
        self.writer = writer
        self.state = None

    def observe(self, state, command, command_stamp):
        self.state = state
        if not state.valid:
            self.sample(command, command_stamp)

    def sample(self, command, command_stamp):
        if self.state is not None and self.state.stamp != self.writer.last_stamp:
            self.writer.append(self.state, command, command_stamp)


def read_episode(path):
    lines = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not lines or lines[0].get("type") != "metadata":
        raise ValueError(f"{path}: unsupported episode format")
    if lines[0].get("schema_version") != 2:
        # Version 1 put the origin at a field corner and did not record when the camera saw each object.
        raise ValueError(f"{path}: episode format {lines[0].get('schema_version')} is not 2")
    states = [state_from_dict(row["state"]) for row in lines if row["type"] == "sample"]
    if any(b.stamp <= a.stamp for a, b in pairwise(states)):
        raise ValueError("nonmonotonic episode timestamps")
    outcomes = [row["outcome"] for row in lines if row["type"] == "outcome"]
    return {
        "metadata": lines[0],
        "states": states,
        "outcome": outcomes[-1] if outcomes else "unknown",
    }


def build_windows(states, max_gap=0.25):
    """Turn one recorded robot episode into model inputs and the poses the camera actually saw, which serve as targets."""
    times = np.array([s.stamp for s in states])
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("episode times must be finite and strictly increasing")
    conditions, targets = [], []
    for i, state in enumerate(states):
        future = state.stamp + np.arange(1, 9) * 0.25
        end = int(np.searchsorted(times, future[-1], side="left"))
        while end < len(times) and states[end].robot_observed_stamp < future[-1] - 1e-9:
            end += 1
        if end >= len(times):
            continue
        window = states[i : end + 1]
        if any(not s.valid or not s.finite() or s.frame != state.frame for s in window):
            continue
        t = times[i : end + 1]
        if np.any(np.diff(t) > max_gap + 1e-9):
            continue
        observations = {}
        for sample in window:
            observations[sample.robot_observed_stamp] = sample.robot_observed_pose or sample.robot
        observed_times = np.array(sorted(observations))
        if (
            len(observed_times) < 2
            or future[0] < observed_times[0]
            or future[-1] > observed_times[-1]
            or np.any(np.diff(observed_times) > max_gap + 1e-9)
        ):
            continue
        poses = [observations[t] for t in observed_times]
        xy = np.array([(p.x, p.y) for p in poses])
        yaw = np.unwrap([p.theta for p in poses])
        waypoints = np.column_stack(
            [
                np.interp(future, observed_times, xy[:, 0]),
                np.interp(future, observed_times, xy[:, 1]),
                np.interp(future, observed_times, yaw),
            ]
        )
        conditions.append(state_to_features(to_field_state(state)))
        targets.append(waypoints_to_action(waypoints, state.ball, state.goal))
    return (
        np.asarray(conditions, np.float32).reshape(-1, 12),
        np.asarray(targets, np.float32).reshape(-1, 8, 4),
    )
