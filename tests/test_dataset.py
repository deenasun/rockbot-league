import math
from dataclasses import replace

import numpy as np
import pytest

from rockbot_core.dataset import EpisodeWriter, build_windows, read_episode
from rockbot_core.evaluation import goal_crossed, summarize_results
from rockbot_core.learning.features import mirror_action, mirror_features
from rockbot_core.types import Command, Pose2D, State


def states():
    return [
        State(i / 10, Pose2D(0.5 + 0.1 * i / 10, 1, 0), (1, 1), (0, 0), ((1.8, 0.7), (1.8, 1.3)))
        for i in range(31)
    ]


def test_episode_roundtrip_and_no_overwrite(tmp_path):
    path = tmp_path / "episode.jsonl"
    with EpisodeWriter(path, {"operator": "test"}) as writer:
        writer.append(states()[0], Command(0.1, 0), command_stamp=0.0)
        writer.finish("success")
    data = read_episode(path)
    assert data["metadata"]["operator"] == "test"
    assert data["states"][0].robot.x == 0.5
    assert data["outcome"] == "success"
    with pytest.raises(FileExistsError):
        EpisodeWriter(path, {})


def test_future_targets_interpolate_real_timestamps():
    cond, target = build_windows(states())
    assert cond.shape[1] == 12
    assert target.shape[1:] == (8, 4)
    # Position after 0.25 s in the ball-goal frame. Headings are stored as cos and sin.
    assert target[0, 0] == pytest.approx([-0.475, 0, 1, 0])
    assert target[0, -1, 0] == pytest.approx(-0.3)


def test_invalid_frames_and_gaps_exclude_windows():
    samples = states()
    samples[15] = replace(samples[15], valid=False)
    assert len(build_windows(samples)[0]) == 0
    samples = states()[:12] + states()[17:]
    assert len(build_windows(samples)[0]) == 0


def test_heading_wrap_targets_use_short_rotation():
    samples = [
        replace(
            s,
            robot=replace(s.robot, theta=math.radians(179 + s.stamp)),
            robot_observed_pose=replace(s.robot, theta=math.radians(179 + s.stamp)),
        )
        for s in states()
    ]
    _, target = build_windows(samples)
    assert target[0, -1, 3] == pytest.approx(math.sin(math.radians(181)), abs=1e-6)


def test_mirroring_changes_all_y_and_heading_components():
    c = np.array([0.2, 0.3, 0.5, 0.866, 0.6, 0.7, 0.1, 0.2, 0.9, 0.4, 0.9, 0.8])
    y = np.tile([0.1, 0.2, 0.5, 0.866], (8, 1))
    cm, ym = mirror_features(c), mirror_action(y)
    assert cm == pytest.approx([0.2, -0.3, 0.5, -0.866, 0.6, -0.7, 0.1, 0.2, -0.9, 0.4, 0.9, -0.8])
    assert ym[0] == pytest.approx([0.1, -0.2, 0.5, -0.866])


def test_goal_requires_forward_crossing_through_mouth():
    goal = ((1.8, 0.7), (1.8, 1.3))
    assert goal_crossed((1.7, 1), (1.9, 1), goal, 0.035)
    assert not goal_crossed((1.9, 1), (1.7, 1), goal, 0.035)
    assert not goal_crossed((1.7, 0.68), (1.9, 0.68), goal, 0.035)
    assert not goal_crossed((1.9, 1), (2, 1), goal, 0.035)


def test_evaluation_does_not_count_duplicate_runs_as_saved_starts():
    results = [
        {"start_id": "01", "success": True, "elapsed_s": 10},
        {"start_id": "01", "success": True, "elapsed_s": 12},
    ]
    with pytest.raises(ValueError):
        summarize_results(results)
    report = summarize_results([{"start_id": "01", "success": True, "elapsed_s": 61}])
    assert report["successes"] == 0
    assert not report["target_met"]


def test_arbitrary_ids_cannot_satisfy_saved_start_target():
    results = [{"start_id": f"fake{i}", "success": True, "elapsed_s": 10.0} for i in range(20)]
    with pytest.raises(ValueError):
        summarize_results(results)


def test_invalid_transition_between_capture_ticks_is_preserved(tmp_path):
    from rockbot_core.dataset import EpisodeCapture

    path = tmp_path / "episode.jsonl"
    samples = states()
    with EpisodeWriter(path, {}) as writer:
        capture = EpisodeCapture(writer)
        capture.observe(samples[0], Command(), 0.0)
        capture.sample(Command(), 0.0)
        capture.observe(replace(samples[1], valid=False), Command(), 0.1)
        capture.observe(samples[2], Command(), 0.2)
        capture.sample(Command(), 0.2)
    assert [s.valid for s in read_episode(path)["states"]] == [True, False, True]


def test_prediction_labels_use_actual_visual_poses():
    samples = [
        replace(
            s,
            stamp=s.stamp + 0.03,
            robot=replace(s.robot, x=s.robot.x + 99),
            robot_observed_pose=s.robot,
        )
        for s in states()
    ]
    _, targets = build_windows(samples)
    assert targets[0, 0, 0] == pytest.approx(-0.472)
