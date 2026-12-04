"""Write a JSON file showing how one recorded episode turned into dataset rows. Useful for explaining or drawing the process.

uv run python -m rockbot_core.data.example --episode data/raw/v1/wrong_side/episode_0001 --dataset data/dataset/v1.zarr

For each dataset row from the episode, the file lists:

- its time, and the raw row and video frame it came from (video frame i matches raw row i)
- the raw rows its labels came from
- the state values, by name
- the waypoint labels as stored (x, y, cos, sin in the ball-goal frame) and converted back to field coordinates

Before writing, the script checks that these rows match what is in the zarr.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro

from rockbot_core.data.build_dataset import (
    compact_json,
    episode_rows,
    label_offsets,
    load_episode,
    sample_rows,
)
from rockbot_core.field import WAYPOINT_DT
from rockbot_core.learning.data import load_dataset
from rockbot_core.learning.features import ACTION_NAMES, STATE_NAMES, action_to_waypoints


@dataclass
class ExampleConfig:
    # The raw episode folder, data/raw/<collection>/<scene>/episode_<seed>.
    episode: Path = Path("data/raw/v1/wrong_side/episode_0001")
    # The zarr dataset built from that episode's collection.
    dataset: Path = Path("data/dataset/v1.zarr")
    # Where to write the result. Defaults to <dataset name>_example_<scene>_<seed>.json next to the dataset.
    out: Path | None = None


def dataset_offset(dataset, source):
    """Return the zarr row index where this episode starts, ignoring mirrored copies."""
    data = load_dataset(dataset)
    starts = np.concatenate([[0], data.episode_ends[:-1]])
    for start, episode_source, mirrored in zip(starts, data.episode_source, data.episode_mirrored):
        if episode_source == source and not mirrored:
            return int(start), data
    raise ValueError(f"{source} is not in {dataset}")


def write_example(episode, dataset, out=None):
    episode = Path(episode)
    meta, arrays = load_episode(episode)
    sample_dt = load_dataset(dataset).attrs["sample_dt"]
    indices = sample_rows(meta, len(arrays["time"]), sample_dt)
    states, actions = episode_rows(meta, arrays, sample_dt)
    source = "/".join(episode.parts[-3:])
    first_row, data = dataset_offset(dataset, source)
    stored_states = data.states[first_row : first_row + len(states)]
    stored_actions = data.actions[first_row : first_row + len(states)]
    if not (
        np.allclose(stored_states, states, atol=1e-5)
        and np.allclose(stored_actions, actions, atol=1e-5)
    ):
        raise ValueError(f"{episode} no longer matches its rows in {dataset}; rebuild the dataset")

    offsets = label_offsets(meta)
    rows = []
    for row, (index, state, action) in enumerate(zip(indices, states, actions)):
        rows.append(
            {
                "row": row,
                "dataset_row": first_row + row,
                "time": round(float(arrays["time"][index]), 3),
                "raw_row": int(index),
                "video_frame": int(index),
                "label_raw_rows": (index + offsets).tolist(),
                "robot": arrays["robot"][index].round(4).tolist(),
                "ball": arrays["ball"][index].round(4).tolist(),
                "state": {name: round(float(value), 4) for name, value in zip(STATE_NAMES, state)},
                "waypoints_ball_goal": action.astype(np.float64).round(4).tolist(),
                "waypoints_field": action_to_waypoints(action, arrays["ball"][index])
                .round(4)
                .tolist(),
            }
        )

    example = {
        "source": str(episode),
        "dataset": str(dataset),
        "scene": meta["scene"],
        "seed": meta["seed"],
        "side": meta["side"],
        "success": meta["success"],
        "score_time": meta["score_time"],
        "scored_index": meta["scored_index"],
        "videos": {camera: str(episode / f"{camera}.mp4") for camera in meta["cameras"]},
        "video_fps": meta["fps"],
        "sample_dt": sample_dt,
        "waypoint_dt": WAYPOINT_DT,
        "state_names": STATE_NAMES,
        "action_names": ACTION_NAMES,
        "waypoint_frames": {
            "waypoints_ball_goal": "x, y, cos, sin in the frame centered on the ball at that row's "
            "time, x toward the goal",
            "waypoints_field": "x, y, theta in the field frame",
        },
        "rows": rows,
    }
    if out is None:
        out = Path(dataset).with_name(
            f"{Path(dataset).stem}_example_{meta['scene']}_{meta['seed']:04d}.json"
        )
    Path(out).write_text(compact_json(example) + "\n")
    return Path(out), len(rows)


def main():
    config = tyro.cli(ExampleConfig)
    out, count = write_example(config.episode, config.dataset, config.out)
    print(f"{count} rows -> {out}")


if __name__ == "__main__":
    main()
