"""Which real robot recordings build_dataset --real accepts."""

import pytest

from rockbot_core.data.build_dataset import BuildConfig, build
from rockbot_core.dataset import EpisodeWriter
from rockbot_core.learning.data import load_dataset
from rockbot_core.types import Command, Pose2D, State

GOAL = ((1.0, -0.2), (1.0, 0.2))
REAL = {"synthetic": False, "field_width": 2.0, "field_height": 1.5}


def record(path, metadata, outcome="success"):
    with EpisodeWriter(path, metadata) as writer:
        for i in range(41):
            state = State(i / 10, Pose2D(-0.5 + 0.01 * i, 0.0, 0.0), (0.0, 0.0), (0.0, 0.0), GOAL)
            writer.append(state, Command(0.1, 0.0), command_stamp=i / 10)
        writer.finish(outcome)
    return path


def test_a_real_recording_becomes_dataset_rows(tmp_path):
    record(tmp_path / "episodes" / "a.jsonl", {**REAL, "demonstration_source": "teleop"})
    out, _ = build(BuildConfig(real=(tmp_path / "episodes",), out=tmp_path / "real.zarr"))
    data = load_dataset(out)
    assert len(data.states) > 0 and set(data.episode_scene) == {"real"}


@pytest.mark.parametrize(
    "metadata",
    [
        {**REAL, "synthetic": True},
        {"field_width": 2.0, "field_height": 1.5},
        {**REAL, "field_width": 2.0, "field_height": 2.0},
    ],
)
def test_synthetic_or_other_field_recordings_are_rejected(tmp_path, metadata):
    path = record(tmp_path / "a.jsonl", metadata)
    with pytest.raises(ValueError):
        build(BuildConfig(real=(path,), out=tmp_path / "real.zarr"))


def test_policy_rollouts_need_an_explicit_opt_in(tmp_path):
    record(tmp_path / "episodes" / "a.jsonl", {**REAL, "demonstration_source": "flow"})
    with pytest.raises(ValueError, match="no rows"):
        build(BuildConfig(real=(tmp_path / "episodes",), out=tmp_path / "real.zarr"))
    config = BuildConfig(
        real=(tmp_path / "episodes",), out=tmp_path / "opt-in.zarr", include_policy_rollouts=True
    )
    assert len(load_dataset(build(config)[0]).states) > 0
