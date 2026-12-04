import json

import numpy as np
import pytest
import zarr

from rockbot_core.data.build_dataset import BuildConfig, build
from rockbot_core.data.example import write_example
from rockbot_core.data.synthetic import write_collection
from rockbot_core.field import CHUNK_SIZE, CONTROL_DT, PHYSICS_DT, to_ball_goal_frame
from rockbot_core.learning.features import STATE_DIM, STATE_NAMES, mirror_action, mirror_features

RAW_KEYS = {
    "time": (),
    "robot": (3,),
    "robot_velocity": (2,),
    "ball": (2,),
    "ball_velocity": (2,),
    "defender": (3,),
    "command": (2,),
    "plan": (8, 3),
    "odom": (3,),
    "imu": (3,),
    "wheel_positions": (2,),
    "scan": (360,),
}
META_KEYS = {
    "scene",
    "seed",
    "collection",
    "planner",
    "success",
    "score_time",
    "scored_index",
    "duration",
    "control_dt",
    "physics_dt",
    "fps",
    "cameras",
    "video_size",
    "initial",
    "side",
    "created",
}


def write_line_episode(folder, scene="kickoff", seed=0, success=True, rows=200, scored_index=120):
    """Make an episode in the raw recorder format: a robot driving along y = 0.1 at 0.2 m/s toward a ball at (0.3, 0.0)."""
    folder.mkdir(parents=True)
    time = np.arange(rows) * CONTROL_DT
    robot = np.stack([-0.5 + 0.2 * time, np.full(rows, 0.1), np.zeros(rows)], axis=1)
    ball = np.tile([0.3, 0.0], (rows, 1))
    arrays = {
        "time": time,
        "robot": robot,
        "robot_velocity": np.tile([0.2, 0.0], (rows, 1)),
        "ball": ball,
        "ball_velocity": np.zeros((rows, 2)),
        "defender": np.full((rows, 3), np.nan),
        "command": np.tile([0.2, 0.0], (rows, 1)),
        "plan": np.repeat(robot[:, None], 8, axis=1),
        "odom": robot.copy(),
        "imu": np.zeros((rows, 3)),
        "wheel_positions": np.zeros((rows, 2)),
        "scan": np.full((rows, 360), 3.5, dtype=np.float16),
    }
    arrays["command"][-1] = 0.0
    np.savez_compressed(folder / "states.npz", **arrays)
    meta = {
        "scene": scene,
        "seed": seed,
        "collection": "test",
        "planner": "scripted",
        "success": success,
        "score_time": scored_index * CONTROL_DT if success else None,
        "scored_index": scored_index if success else None,
        "duration": float(time[-1]),
        "control_dt": CONTROL_DT,
        "physics_dt": PHYSICS_DT,
        "fps": 20,
        "cameras": ["overhead"],
        "video_size": [320, 240],
        "initial": {"robot": robot[0].tolist(), "ball": ball[0].tolist(), "defender": None},
        "side": None,
        "created": "2026-12-03T12:00:00",
    }
    (folder / "meta.json").write_text(json.dumps(meta))
    return arrays


def test_labels_are_future_poses_in_the_row_ball_goal_frame(tmp_path):
    raw = tmp_path / "raw" / "test"
    arrays = write_line_episode(raw / "kickoff" / "episode_0000")
    out, preview = build(BuildConfig(raw=(raw,), out=tmp_path / "dataset" / "line.zarr"))

    root = zarr.open_group(str(out), mode="r")
    states, actions = root["data/state"][:], root["data/action"][:]
    # 20 Hz rows 0, 2, ..., 120: one every 10 Hz up to the goal.
    assert states.shape == (61, STATE_DIM) and actions.shape == (61, CHUNK_SIZE, 4)
    assert states.dtype == np.float32 and actions.dtype == np.float32
    assert list(root["meta/episode_ends"][:]) == [61]

    row = 10  # Index 20 in the 20 Hz rows.
    expected = to_ball_goal_frame(arrays["robot"][20 + 5 * np.arange(1, 9)], arrays["ball"][20])
    np.testing.assert_allclose(actions[row, :, :2], expected[:, :2], atol=1e-6)
    np.testing.assert_allclose(actions[row, :, 2], np.cos(expected[:, 2]), atol=1e-6)
    np.testing.assert_allclose(actions[row, :, 3], np.sin(expected[:, 2]), atol=1e-6)
    robot_in_frame = to_ball_goal_frame(arrays["robot"][20], arrays["ball"][20])
    np.testing.assert_allclose(states[row, :2], robot_in_frame[:2], atol=1e-6)

    assert list(root["meta/episode_scene"][:]) == ["kickoff"]
    assert list(root["meta/episode_source"][:]) == ["test/kickoff/episode_0000"]
    assert root.attrs["state_names"] == STATE_NAMES
    loaded = json.loads(preview.read_text())
    assert loaded["rows"] == 61 and loaded["first_rows"][0]["state"]["defender_present"] == 0.0


def test_failures_are_dropped_unless_asked_and_labels_stay_complete(tmp_path):
    raw = tmp_path / "raw" / "test"
    write_line_episode(raw / "kickoff" / "episode_0000")
    write_line_episode(raw / "kickoff" / "episode_0001", seed=1, success=False, rows=100)
    out, _ = build(BuildConfig(raw=(raw,), out=tmp_path / "kept.zarr"))
    assert list(zarr.open_group(str(out), mode="r")["meta/episode_ends"][:]) == [61]

    out, _ = build(BuildConfig(raw=(raw,), out=tmp_path / "all.zarr", include_failures=True))
    # The failed episode has 100 rows, and a full label needs 40 rows after the sample, so rows 0, 2, ..., 58 are kept.
    assert list(zarr.open_group(str(out), mode="r")["meta/episode_ends"][:]) == [61, 61 + 30]


def test_mirror_adds_the_reflected_episode(tmp_path):
    raw = tmp_path / "raw" / "test"
    write_line_episode(raw / "kickoff" / "episode_0000")
    out, _ = build(BuildConfig(raw=(raw,), out=tmp_path / "mirrored.zarr", mirror=True))
    root = zarr.open_group(str(out), mode="r")
    assert list(root["meta/episode_ends"][:]) == [61, 122]
    assert list(root["meta/episode_mirrored"][:]) == [False, True]
    assert list(root["meta/episode_source"][:]) == ["test/kickoff/episode_0000"] * 2
    states, actions = root["data/state"][:], root["data/action"][:]
    np.testing.assert_allclose(states[61:], mirror_features(states[:61]))
    np.testing.assert_allclose(actions[61:], mirror_action(actions[:61]))


def test_synthetic_collection_matches_the_raw_format(tmp_path):
    metas = write_collection(tmp_path / "synthetic", episodes_per_scene=2)
    assert len(metas) == 6
    folders = sorted((tmp_path / "synthetic").glob("*/episode_*"))
    assert [folder.name for folder in folders[:2]] == ["episode_0000", "episode_0001"]
    for folder in folders:
        meta = json.loads((folder / "meta.json").read_text())
        assert set(meta) == META_KEYS
        with np.load(folder / "states.npz") as states:
            count = len(states["time"])
            for key, shape in RAW_KEYS.items():
                assert states[key].shape == (count, *shape), key
            assert states["scan"].dtype == np.float16
            assert np.all(states["command"][-1] == 0)
            assert np.isnan(states["defender"]).all() == (meta["scene"] != "defender")
        if meta["success"]:
            assert count - 1 - meta["scored_index"] >= 40
        trajectory = json.loads((folder / "trajectory.json").read_text())
        assert len(trajectory["time"]) == (count + 1) // 2


def test_example_rows_match_the_dataset_and_the_raw_poses(tmp_path):
    raw = tmp_path / "raw" / "test"
    arrays = write_line_episode(raw / "kickoff" / "episode_0000")
    out, _ = build(BuildConfig(raw=(raw,), out=tmp_path / "dataset" / "line.zarr", mirror=True))
    path, count = write_example(raw / "kickoff" / "episode_0000", out)
    example = json.loads(path.read_text())
    assert path.name == "line_example_kickoff_0000.json" and count == 61 == len(example["rows"])
    row = example["rows"][10]
    assert (
        row["raw_row"] == row["video_frame"] == 20
        and row["dataset_row"] == 10
        and row["time"] == 1.0
    )
    assert row["label_raw_rows"] == list(range(25, 61, 5))
    np.testing.assert_allclose(
        np.array(row["waypoints_field"])[:, :2],
        arrays["robot"][row["label_raw_rows"], :2],
        atol=1e-3,
    )
    assert list(row["state"]) == STATE_NAMES


def test_missing_raw_folder_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        build(BuildConfig(raw=(tmp_path / "nothing",), out=tmp_path / "out.zarr"))
