"""Turn raw episodes into the training dataset, a zarr file laid out like the Push-T replay buffer.

uv run python -m rockbot_core.data.build_dataset --raw data/raw/v1 --out data/dataset/v1.zarr --mirror

The dataset has one row for each 10 Hz sample. A row's input is the state features at that moment. Its label is where the robot actually was 0.25, 0.5, ... seconds later (CHUNK_SIZE poses), written in that row's ball-goal frame: the origin at the ball and +x pointing at the goal.

Rows stop when the ball reaches the goal. The recording keeps going for POST_GOAL_TIME after that, so every row that is kept has all of its label poses. --mirror also adds a copy of each episode flipped across the field's center line.
"""

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import tyro
import zarr

from rockbot_core.field import CHUNK_SIZE, WAYPOINT_DT, FieldState
from rockbot_core.learning.features import (
    ACTION_NAMES,
    STATE_NAMES,
    mirror_action,
    mirror_features,
    state_to_features,
    waypoints_to_action,
)

REQUIRED_ARRAYS = ["time", "robot", "robot_velocity", "ball", "ball_velocity", "defender"]


@dataclass
class BuildConfig:
    # Real robot recordings (JSONL files) or folders that contain them.
    real: tuple[Path, ...] = ()
    # Also use episodes driven by a learned policy as demonstrations. Off unless you ask for it.
    include_policy_rollouts: bool = False
    # Simulated collection folders, laid out as data/raw/<collection>/<scene>/episode_<seed>/.
    raw: tuple[Path, ...] = ()
    # The zarr file to write. A <name>_preview.json is written next to it.
    out: Path = Path("data/dataset/v1.zarr")
    # Also add a copy of every episode flipped across the field's center line.
    mirror: bool = False
    # Keep episodes that did not score, but only the rows whose label is complete.
    include_failures: bool = False
    # Seconds between rows.
    sample_dt: float = 0.1
    # How many rows to put in the preview.
    preview_rows: int = 5


def find_episodes(raw_folder):
    return sorted(path.parent for path in Path(raw_folder).glob("**/meta.json"))


def load_episode(folder):
    meta = json.loads((folder / "meta.json").read_text())
    with np.load(folder / "states.npz") as states:
        missing = [key for key in REQUIRED_ARRAYS if key not in states]
        if missing:
            raise KeyError(f"{folder}/states.npz is missing {missing}")
        arrays = {key: states[key] for key in REQUIRED_ARRAYS}
    return meta, arrays


def label_offsets(meta):
    """How many raw rows separate a sample from each of its CHUNK_SIZE labels, which are WAYPOINT_DT apart."""
    return round(WAYPOINT_DT / meta["control_dt"]) * np.arange(1, CHUNK_SIZE + 1)


def sample_rows(meta, count, sample_dt):
    """Pick which raw rows become dataset rows: one every sample_dt, stopping at the goal or when the recording no longer covers a full label."""
    last = count - 1 - label_offsets(meta)[-1]
    if meta.get("scored_index") is not None:
        last = min(last, meta["scored_index"])
    return np.arange(0, last + 1, round(sample_dt / meta["control_dt"]))


def row_state(arrays, index):
    defender = arrays["defender"][index]
    return FieldState(
        time=float(arrays["time"][index]),
        robot=arrays["robot"][index],
        robot_velocity=arrays["robot_velocity"][index],
        ball=arrays["ball"][index],
        ball_velocity=arrays["ball_velocity"][index],
        defender=None if np.isnan(defender).any() else defender,
    )


def episode_rows(meta, arrays, sample_dt):
    """Build one episode's inputs, shape (n, STATE_DIM), and labels, shape (n, CHUNK_SIZE, 4)."""
    offsets = label_offsets(meta)
    states, actions = [], []
    for index in sample_rows(meta, len(arrays["time"]), sample_dt):
        state = row_state(arrays, index)
        states.append(state_to_features(state))
        actions.append(waypoints_to_action(arrays["robot"][index + offsets], state.ball))
    if not states:
        return np.zeros((0, len(STATE_NAMES)), np.float32), np.zeros(
            (0, CHUNK_SIZE, len(ACTION_NAMES)), np.float32
        )
    return np.array(states), np.array(actions)


def compact_json(data):
    """Write JSON with each innermost list of numbers kept on one line, so the file stays readable."""
    text = json.dumps(data, indent=2)
    return re.sub(
        r"\[\s+([-0-9.e,\s]+?)\s+\]",
        lambda match: "[" + " ".join(match.group(1).split()) + "]",
        text,
    )


def build(config):
    episodes = []
    for raw_folder in config.raw:
        episodes += [(raw_folder, folder) for folder in find_episodes(raw_folder)]
    for path in config.real:
        paths = [path] if path.is_file() else sorted(path.glob("**/*.jsonl"))
        episodes += [(p.parent, p) for p in paths]
    if not episodes:
        raise FileNotFoundError(
            f"no episodes (meta.json or .jsonl) under {[str(f) for f in (*config.raw, *config.real)]}"
        )

    states, actions, ends, scenes, mirrored, sources = [], [], [], [], [], []
    stats = {}
    total_rows = 0
    for raw_folder, folder in episodes:
        real_rows = None
        if folder.is_file():
            from rockbot_core.dataset import build_windows, read_episode
            from rockbot_core.field import FIELD_LENGTH, FIELD_WIDTH

            episode = read_episode(folder)
            metadata = episode["metadata"]
            if metadata.get("synthetic", True):
                raise ValueError(f"{folder}: synthetic or unlabeled recording, not real data")
            size = (metadata.get("field_width"), metadata.get("field_height"))
            if size != (FIELD_LENGTH, FIELD_WIDTH):
                raise ValueError(f"{folder}: recorded on a {size} field, not 2.0 x 1.5 m")
            source_kind = episode["metadata"].get("demonstration_source", "unknown")
            if source_kind in ("flow", "policy") and not config.include_policy_rollouts:
                continue
            samples = episode["states"]
            real_rows = build_windows(samples)
            meta = {
                "scene": "real",
                "success": episode["outcome"] == "success",
                "duration": samples[-1].stamp - samples[0].stamp if samples else 0,
            }
        else:
            meta, arrays = load_episode(folder)
        scene = meta["scene"]
        scene_stats = stats.setdefault(
            scene,
            {
                "total": 0,
                "kept": 0,
                "success": 0,
                "rows": 0,
                "duration": [],
                "score_time": [],
                "left": 0,
                "right": 0,
            },
        )
        scene_stats["total"] += 1
        scene_stats["success"] += bool(meta["success"])
        if not meta["success"] and not config.include_failures:
            continue
        episode_states, episode_actions = (
            real_rows if real_rows is not None else episode_rows(meta, arrays, config.sample_dt)
        )
        if len(episode_states) == 0:
            continue

        # Simulated episodes are named <collection>/<scene>/episode_<seed>. Real ones use the recording's full path.
        source = (
            str(folder.resolve())
            if folder.is_file()
            else folder.relative_to(Path(raw_folder).parent).as_posix()
        )
        copies = [(episode_states, episode_actions, False)]
        if config.mirror:
            copies.append((mirror_features(episode_states), mirror_action(episode_actions), True))
        for copy_states, copy_actions, is_mirror in copies:
            states.append(copy_states)
            actions.append(copy_actions)
            total_rows += len(copy_states)
            ends.append(total_rows)
            scenes.append(scene)
            mirrored.append(is_mirror)
            sources.append(source)

        scene_stats["kept"] += 1
        scene_stats["rows"] += len(episode_states) * len(copies)
        scene_stats["duration"].append(meta["duration"])
        if meta.get("score_time") is not None:
            scene_stats["score_time"].append(meta["score_time"])
        if meta.get("side") in ("left", "right"):
            scene_stats[meta["side"]] += 1

    if not states:
        raise ValueError("no rows: every episode was a failure or too short for a full label")
    states = np.concatenate(states).astype(np.float32)
    actions = np.concatenate(actions).astype(np.float32)

    config.out.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(config.out), mode="w", zarr_format=2)
    root.create_array("data/state", data=states)
    root.create_array("data/action", data=actions)
    root.create_array("meta/episode_ends", data=np.array(ends, dtype=np.int64))
    root.create_array("meta/episode_scene", data=np.array(scenes))
    root.create_array("meta/episode_mirrored", data=np.array(mirrored))
    root.create_array("meta/episode_source", data=np.array(sources))
    root.attrs.update(
        {
            "state_names": STATE_NAMES,
            "action_names": ACTION_NAMES,
            "chunk_size": CHUNK_SIZE,
            "waypoint_dt": WAYPOINT_DT,
            "sample_dt": config.sample_dt,
            "raw": [str(folder) for folder in config.raw],
            "real": [str(path) for path in config.real],
            "mirror": config.mirror,
            "include_failures": config.include_failures,
            "created": datetime.now().isoformat(timespec="seconds"),
        }
    )

    preview = {
        "dataset": str(config.out),
        "rows": len(states),
        "episodes": len(ends),
        "state_names": STATE_NAMES,
        "action_names": ACTION_NAMES,
        "action_shape": list(actions.shape[1:]),
        "first_rows": [
            {
                "episode": sources[0],
                "row": row,
                "state": {
                    name: round(float(value), 4) for name, value in zip(STATE_NAMES, states[row])
                },
                "action": actions[row].astype(np.float64).round(4).tolist(),
            }
            for row in range(min(config.preview_rows, ends[0]))
        ],
    }
    preview_path = config.out.with_name(config.out.stem + "_preview.json")
    preview_path.write_text(compact_json(preview) + "\n")
    print_stats(stats, len(states), len(ends), config)
    return config.out, preview_path


def print_stats(stats, rows, episodes, config):
    print(
        f"{'scene':<12} {'kept':>9} {'success':>8} {'rows':>7} {'duration':>9} {'score':>7} {'left/right':>11}"
    )
    for scene, values in sorted(stats.items()):
        kept = f"{values['kept']}/{values['total']}"
        success = values["success"] / values["total"]
        duration = np.mean(values["duration"]) if values["duration"] else float("nan")
        score = np.mean(values["score_time"]) if values["score_time"] else float("nan")
        sides = f"{values['left']}/{values['right']}"
        print(
            f"{scene:<12} {kept:>9} {success:>8.2f} {values['rows']:>7} {duration:>8.1f}s {score:>6.1f}s {sides:>11}"
        )
    mirror = ", mirrored" if config.mirror else ""
    print(f"{rows} rows from {episodes} episodes{mirror} -> {config.out}")


def main():
    build(tyro.cli(BuildConfig))


if __name__ == "__main__":
    main()
