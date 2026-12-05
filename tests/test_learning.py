from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from rockbot_core.types import Limits, Pose2D, State


def scene():
    return State(10, Pose2D(-0.4, 0, 0), (0, 0), (0, 0), ((1, -0.2), (1, 0.2)))


def checkpoint(path, kind="flow"):
    from rockbot_core.learning.data import Normalizer
    from rockbot_core.learning.features import ACTION_NAMES, STATE_NAMES
    from rockbot_core.learning.model import build_policy

    model = build_policy(
        kind, state_dim=12, action_dim=4, chunk_size=8, hidden_dims=(16, 16), time_dim=8
    )
    norm = Normalizer(np.zeros(12), np.ones(12), np.zeros((8, 4)), np.ones((8, 4)))
    payload = {
        "model": model.state_dict(),
        "policy_type": kind,
        "state_dim": 12,
        "action_dim": 4,
        "chunk_size": 8,
        "hidden_dims": [16, 16],
        "time_dim": 8,
        "normalizer": norm.to_dict(),
        "relative_waypoints": True,
        "state_names": STATE_NAMES,
        "action_names": ACTION_NAMES,
        "flow_num_steps": 2,
        "step": 0,
        "config": {},
    }
    torch.save(payload, path)
    return model, payload


def test_flow_backprop_native_checkpoint_and_fallback(tmp_path):
    from rockbot_core.control import validate_trajectory
    from rockbot_core.learning.flow import FlowPlanner

    model, _payload = checkpoint(tmp_path / "placeholder.pt")
    loss = model.compute_loss(torch.zeros(4, 12), torch.zeros(4, 8, 4))
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    planner = FlowPlanner(tmp_path / "placeholder.pt", Limits(), steps=2, seed=106)
    plan = planner.plan(scene())
    assert validate_trajectory(plan, scene(), 10, Limits()) == ""
    assert planner.plans == planner.fallbacks == 1
    assert planner.last_rejection
    assert planner.last_inference_seconds > 0


def test_robot_flow_falls_back_when_sampler_error_has_no_message(tmp_path, monkeypatch):
    from rockbot_core.learning.flow import FlowPlanner

    checkpoint(tmp_path / "placeholder.pt")
    planner = FlowPlanner(tmp_path / "placeholder.pt", Limits(), steps=2)

    def fail(*_args, **_kwargs):
        raise RuntimeError()

    monkeypatch.setattr(planner.sampler, "sample_features", fail)
    plan = planner.plan(scene())

    assert plan.planner.startswith("geometric")
    assert planner.fallbacks == 1
    assert planner.last_rejection == "RuntimeError"


def test_robot_flow_uses_state_without_field_state_adapter(tmp_path, monkeypatch):
    from rockbot_core.learning import flow

    model, payload = checkpoint(tmp_path / "valid.pt", kind="mse")
    for weight in model.parameters():
        weight.data.zero_()
    actions = np.zeros((8, 4), dtype=np.float32)
    actions[:, 0] = np.arange(1, 9) * 0.025
    actions[:, 2] = 1.0
    model.network[-1].bias.data = torch.tensor(actions.flatten())
    payload["model"] = model.state_dict()
    torch.save(payload, tmp_path / "valid.pt")

    def unexpected_conversion(_state):
        raise AssertionError("robot planning entered the offline FieldState path")

    monkeypatch.setattr(flow, "to_field_state", unexpected_conversion, raising=False)
    planner = flow.FlowPlanner(tmp_path / "valid.pt", Limits(), steps=2)
    plan = planner.plan(scene())

    assert plan.planner == "flow"
    assert len(plan.poses) == 8
    assert plan.poses[0].x == pytest.approx(-0.375)
    assert plan.poses[-1].x == pytest.approx(-0.2)
    assert planner.plans == 1 and planner.fallbacks == 0


def test_native_features_and_measured_goal_roundtrip():
    from rockbot_core.field import to_field_state
    from rockbot_core.learning.features import (
        action_to_waypoints,
        state_to_features,
        waypoints_to_action,
    )

    s = scene()
    assert state_to_features(to_field_state(s)) == pytest.approx(
        [-0.4, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0]
    )
    moved = replace(s, goal=((0.0, 0.8), (0.0, 1.2)))
    features = state_to_features(to_field_state(moved))
    assert features[:4] == pytest.approx([0, 0.4, 0, -1], abs=1e-6)
    poses = np.array([[-0.3, 0.1, 0.2], [-0.2, 0.2, 0.3]])
    encoded = waypoints_to_action(poses, moved.ball, moved.goal)
    np.testing.assert_allclose(
        action_to_waypoints(encoded, moved.ball, moved.goal), poses, atol=1e-6
    )


def test_robot_state_encodes_rotated_goal_and_missing_defender():
    from rockbot_core.field import to_field_state
    from rockbot_core.learning.features import state_to_features

    s = replace(scene(), goal=((0.0, 0.8), (0.0, 1.2)))
    expected = [0, 0.4, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0]
    features = state_to_features(s)

    np.testing.assert_allclose(features, expected, atol=1e-6)
    np.testing.assert_allclose(features, state_to_features(to_field_state(s)), atol=1e-6)
    assert features.dtype == np.float32


def test_checkpoint_rejects_different_feature_meanings(tmp_path):
    from rockbot_core.learning.flow import FlowPlanner

    _, payload = checkpoint(tmp_path / "bad.pt")
    payload["state_names"] = list(reversed(payload["state_names"]))
    torch.save(payload, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="features"):
        FlowPlanner(tmp_path / "bad.pt", Limits())


def test_finetuning_preserves_checkpoint_normalizer(tmp_path):
    pytest.importorskip("tyro")
    from rockbot_core.learning.train import TrainConfig, initialize_policy

    _, payload = checkpoint(tmp_path / "base.pt")
    config = TrainConfig(init_checkpoint=tmp_path / "base.pt", hidden_dims=(32, 32))
    model, norm = initialize_policy(
        config, np.ones((3, 12)) * 10, np.ones((3, 8, 4)) * 10, torch.device("cpu")
    )
    assert norm.to_dict() == payload["normalizer"]
    assert config.hidden_dims == (16, 16)
    assert config.time_dim == 8
    assert model.state_dict().keys() == payload["model"].keys()


def test_zero_checkpoint_scale_is_rejected(tmp_path):
    from rockbot_core.learning.flow import FlowPlanner

    _, payload = checkpoint(tmp_path / "bad.pt")
    payload["normalizer"]["state_std"][0] = 0
    torch.save(payload, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="normalizer"):
        FlowPlanner(tmp_path / "bad.pt", Limits())


def test_dataset_checks_feature_names(tmp_path):
    zarr = pytest.importorskip("zarr")
    from rockbot_core.learning.data import load_dataset

    root = zarr.open_group(str(tmp_path / "bad.zarr"), mode="w", zarr_format=2)
    root.attrs.update({"state_names": ["wrong"] * 12, "action_names": ["x", "y", "cos", "sin"]})
    with pytest.raises(ValueError, match="features"):
        load_dataset(tmp_path / "bad.zarr")


def test_episode_and_mirror_share_split():
    from rockbot_core.learning.data import EpisodeData, split_by_episode

    data = EpisodeData(
        np.zeros((8, 12)),
        np.zeros((8, 8, 4)),
        np.array([2, 4, 6, 8]),
        np.array(["one"] * 4),
        np.array(["a", "a", "b", "b"]),
        np.array([False, True] * 2),
        {},
    )
    train, val = split_by_episode(data, 0.5, 0)
    assert set(train) == set(range(4)) or set(train) == set(range(4, 8))
    assert set(val) == set(range(8)) - set(train)
