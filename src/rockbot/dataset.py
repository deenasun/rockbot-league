"""Versioned episode recording and leakage-free trajectory training windows."""

import json
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

import numpy as np

from .types import Pose2D, State


def state_from_dict(data):
    d = dict(data)
    d["robot"] = Pose2D(**d["robot"])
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
        self._write({"type": "metadata", "schema_version": 1, **metadata})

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
    """Downsample valid observations without dropping brief invalid transitions."""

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
    if not lines or lines[0].get("schema_version") != 1 or lines[0].get("type") != "metadata":
        raise ValueError(f"{path}: unsupported episode format")
    states = [state_from_dict(row["state"]) for row in lines if row["type"] == "sample"]
    if any(b.stamp <= a.stamp for a, b in pairwise(states)):
        raise ValueError("nonmonotonic episode timestamps")
    outcomes = [row["outcome"] for row in lines if row["type"] == "outcome"]
    return {
        "metadata": lines[0],
        "states": states,
        "outcome": outcomes[-1] if outcomes else "unknown",
    }


def state_features(state, width, height):
    r = state.robot
    return np.array(
        [
            r.x / width,
            r.y / height,
            np.sin(r.theta),
            np.cos(r.theta),
            state.ball[0] / width,
            state.ball[1] / height,
            *state.ball_velocity,
            state.goal[0][0] / width,
            state.goal[0][1] / height,
            state.goal[1][0] / width,
            state.goal[1][1] / height,
        ],
        dtype=np.float32,
    )


def build_windows(states, width, height, max_gap=0.25):
    if width <= 0 or height <= 0:
        raise ValueError("field dimensions must be positive")
    times = np.array([s.stamp for s in states])
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("episode times must be finite and strictly increasing")
    conditions, targets = [], []
    for i, state in enumerate(states):
        future = state.stamp + np.arange(1, 9) * 0.25
        end = int(np.searchsorted(times, future[-1], side="left"))
        if end >= len(times):
            continue
        window = states[i : end + 1]
        if any(not s.valid or not s.finite() or s.frame != state.frame for s in window):
            continue
        t = times[i : end + 1]
        if np.any(np.diff(t) > max_gap + 1e-9):
            continue
        xy = np.array([(s.robot.x, s.robot.y) for s in window])
        yaw = np.unwrap([s.robot.theta for s in window])
        dx = (np.interp(future, t, xy[:, 0]) - state.robot.x) / width
        dy = (np.interp(future, t, xy[:, 1]) - state.robot.y) / height
        dtheta = np.interp(future, t, yaw) - state.robot.theta
        conditions.append(state_features(state, width, height))
        targets.append(np.column_stack([dx, dy, np.sin(dtheta), np.cos(dtheta)]))
    return (
        np.asarray(conditions, np.float32).reshape(-1, 12),
        np.asarray(targets, np.float32).reshape(-1, 8, 4),
    )


def split_episodes(paths, seed=106, validation_fraction=0.2):
    paths = sorted({str(Path(path).resolve()) for path in paths})
    if len(paths) < 2 or not 0 < validation_fraction < 1:
        raise ValueError("need at least two episodes and a split between zero and one")
    order = np.random.default_rng(seed).permutation(len(paths))
    n = max(1, min(len(paths) - 1, round(len(paths) * validation_fraction)))
    return [paths[i] for i in order[n:]], [paths[i] for i in order[:n]]


def mirror_sample(condition, target):
    c, y = condition.copy(), target.copy()
    c[[1, 5]] = 1 - c[[1, 5]]
    c[[2, 7]] *= -1
    # Reflection reverses the ordering of the two goal endpoints.
    c[8:12] = [condition[10], 1 - condition[11], condition[8], 1 - condition[9]]
    y[:, [1, 2]] *= -1
    return c, y


def prepare_dataset(paths, output, width, height, seed=106, mirror=False):
    train, validation = split_episodes(paths, seed)
    arrays = {}
    for name, group in [("train", train), ("val", validation)]:
        cs, ys = [], []
        for path in group:
            episode = read_episode(path)
            metadata = episode["metadata"]
            for key, expected in [("field_width", width), ("field_height", height)]:
                if key in metadata and abs(metadata[key] - expected) > 1e-6:
                    raise ValueError(f"{path}: field dimensions differ from dataset")
            c, y = build_windows(episode["states"], width, height)
            cs.extend(c)
            ys.extend(y)
            if mirror and name == "train":
                for ci, yi in zip(c, y):
                    cm, ym = mirror_sample(ci, yi)
                    cs.append(cm)
                    ys.append(ym)
        if not cs:
            raise ValueError(f"no valid 2-second windows in {name} episodes")
        arrays[f"{name}_condition"] = np.asarray(cs, np.float32)
        arrays[f"{name}_target"] = np.asarray(ys, np.float32)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays, width=width, height=height, schema_version=1)
    manifest = {
        "train": train,
        "validation": validation,
        "seed": seed,
        "mirror_train": mirror,
        "width": width,
        "height": height,
        "schema_version": 1,
    }
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {key: list(value.shape) for key, value in arrays.items()}
