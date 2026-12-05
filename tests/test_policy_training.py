import numpy as np
import pytest
import torch

from rockbot_core import runlog
from rockbot_core.data.build_dataset import BuildConfig, build
from rockbot_core.data.synthetic import write_collection
from rockbot_core.field import CHUNK_SIZE, FieldState, goal_heading
from rockbot_core.learning.data import ChunkDataset, Normalizer, load_dataset, split_by_episode
from rockbot_core.learning.evaluation import chunk_side, draw_samples, symmetric_start
from rockbot_core.learning.features import (
    ACTION_NAMES,
    STATE_DIM,
    STATE_NAMES,
    action_to_offsets,
    action_to_waypoints,
    mirror_action,
    mirror_features,
    mirror_poses,
    mirror_state,
    offsets_to_action,
    state_to_features,
    waypoints_to_action,
)
from rockbot_core.learning.model import FlowMatchingPolicy, MSEPolicy, build_policy
from rockbot_core.learning.placeholder import create as create_placeholder
from rockbot_core.learning.progression import tile_label, write_run_progressions
from rockbot_core.learning.samples import run_samples
from rockbot_core.learning.train import TrainConfig, run_training
from rockbot_core.planners.flow import FlowSampler


def random_state(rng, defender=True):
    return FieldState(
        time=0.0,
        robot=np.array(
            [rng.uniform(-0.9, 0.9), rng.uniform(-0.7, 0.7), rng.uniform(-np.pi, np.pi)]
        ),
        robot_velocity=rng.uniform(-0.2, 0.2, 2),
        ball=np.array([rng.uniform(-0.9, 0.9), rng.uniform(-0.7, 0.7)]),
        ball_velocity=rng.uniform(-0.3, 0.3, 2),
        defender=np.array([0.7, rng.uniform(-0.5, 0.5), np.pi]) if defender else None,
    )


def test_offline_sampler_accepts_encoded_features(tmp_path):
    checkpoint = create_placeholder(tmp_path / "placeholder.pt")
    sampler = FlowSampler(checkpoint, num_steps=2, seed=3)
    state = symmetric_start()
    expected = sampler.plan(state)

    sampler.reset(seed=3)
    actual = sampler.sample_features(state_to_features(state), state.ball, state.goal)[0]
    assert actual.shape == (8, 3)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_features_of_a_known_state():
    state = FieldState(
        time=0.0,
        robot=np.array([-0.3, 0.0, 0.0]),
        robot_velocity=np.zeros(2),
        ball=np.array([0.0, 0.0]),
        ball_velocity=np.array([0.1, 0.0]),
        defender=None,
    )
    features = dict(zip(STATE_NAMES, state_to_features(state)))
    assert len(STATE_NAMES) == STATE_DIM == 12 and ACTION_NAMES == ["x", "y", "cos", "sin"]
    assert features["robot_x"] == pytest.approx(-0.3) and features["robot_y"] == pytest.approx(0.0)
    assert features["robot_cos"] == pytest.approx(1.0) and features["robot_sin"] == pytest.approx(
        0.0
    )
    assert features["ball_velocity_x"] == pytest.approx(0.1)
    assert features["goal_distance"] == pytest.approx(1.0)
    assert features["defender_present"] == 0.0 and features["defender_x"] == 0.0


def test_features_follow_the_ball_goal_frame():
    ball = np.array([0.5, 0.5])
    heading = goal_heading(ball)
    behind = ball - 0.2 * np.array([np.cos(heading), np.sin(heading)])
    left_of_ball = ball + 0.1 * np.array([-np.sin(heading), np.cos(heading)])
    state = FieldState(
        time=0.0,
        robot=np.array([*behind, heading]),
        robot_velocity=np.zeros(2),
        ball=ball,
        ball_velocity=np.zeros(2),
        defender=np.array([*left_of_ball, 0.0]),
    )
    features = dict(zip(STATE_NAMES, state_to_features(state)))
    assert features["robot_x"] == pytest.approx(-0.2) and features["robot_y"] == pytest.approx(
        0.0, abs=1e-6
    )
    assert features["robot_cos"] == pytest.approx(1.0)
    assert features["defender_x"] == pytest.approx(0.0, abs=1e-6) and features[
        "defender_y"
    ] == pytest.approx(0.1)
    assert features["ball_field_x"] == pytest.approx(0.5) and features["defender_present"] == 1.0


def test_mirroring_features_equals_features_of_the_mirrored_state():
    rng = np.random.default_rng(0)
    for index in range(50):
        state = random_state(rng, defender=index % 2 == 0)
        np.testing.assert_allclose(
            mirror_features(state_to_features(state)),
            state_to_features(mirror_state(state)),
            atol=1e-6,
        )
        waypoints = np.stack(
            [rng.uniform(-0.9, 0.9, 8), rng.uniform(-0.7, 0.7, 8), rng.uniform(-3, 3, 8)], axis=1
        )
        np.testing.assert_allclose(
            mirror_action(waypoints_to_action(waypoints, state.ball)),
            waypoints_to_action(mirror_poses(waypoints), mirror_state(state).ball),
            atol=1e-6,
        )


def test_waypoints_round_trip_through_actions():
    rng = np.random.default_rng(1)
    ball = np.array([0.2, -0.3])
    waypoints = np.stack(
        [rng.uniform(-0.9, 0.9, 8), rng.uniform(-0.7, 0.7, 8), rng.uniform(-3, 3, 8)], axis=1
    )
    action = waypoints_to_action(waypoints, ball)
    assert action.shape == (CHUNK_SIZE, 4)
    back = action_to_waypoints(action, ball)
    np.testing.assert_allclose(back[:, :2], waypoints[:, :2], atol=1e-5)
    np.testing.assert_allclose(np.cos(back[:, 2] - waypoints[:, 2]), 1.0, atol=1e-5)


def test_offsets_are_positions_relative_to_the_robot():
    rng = np.random.default_rng(3)
    features = rng.normal(size=(5, STATE_DIM)).astype(np.float32)
    actions = rng.normal(size=(5, CHUNK_SIZE, 4)).astype(np.float32)
    offsets = action_to_offsets(actions, features)
    np.testing.assert_allclose(
        offsets[:, :, :2], actions[:, :, :2] - features[:, None, :2], atol=1e-6
    )
    np.testing.assert_allclose(offsets[:, :, 2:], actions[:, :, 2:])
    np.testing.assert_allclose(offsets_to_action(offsets, features), actions, atol=1e-6)
    np.testing.assert_allclose(offsets_to_action(offsets[0], features[0]), actions[0], atol=1e-6)


def test_flow_sampling_is_repeatable_with_the_same_noise():
    policy = build_policy("flow", state_dim=12, action_dim=4, chunk_size=8, hidden_dims=(32, 32))
    state = torch.randn(5, 12)
    noise = torch.randn(5, 32)
    first = policy.sample_actions(state, num_steps=4, noise=noise)
    assert first.shape == (5, 8, 4)
    assert torch.equal(first, policy.sample_actions(state, num_steps=4, noise=noise.clone()))
    assert isinstance(build_policy("mse", state_dim=12, action_dim=4, chunk_size=8), MSEPolicy)
    with pytest.raises(ValueError):
        build_policy("diffusion", state_dim=12, action_dim=4, chunk_size=8)


def test_flow_splits_two_modes_and_one_step_matches_mse():
    """Train on one state with two equally likely answers, +1 and -1.

    The MSE model should learn their average. The flow model with ten steps should sample both answers, and with one step it should land on the average, as the proposal predicts.
    """
    torch.manual_seed(0)
    flow = FlowMatchingPolicy(
        state_dim=1, action_dim=1, chunk_size=1, hidden_dims=(64, 64), time_dim=16
    )
    mse = MSEPolicy(state_dim=1, action_dim=1, chunk_size=1, hidden_dims=(64, 64))
    for policy in (flow, mse):
        optimizer = torch.optim.Adam(policy.parameters(), lr=3e-3)
        for _ in range(1500):
            action = torch.where(torch.rand(256, 1, 1) < 0.5, -1.0, 1.0)
            loss = policy.compute_loss(torch.zeros(256, 1), action)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    state = torch.zeros(2000, 1)
    noise = torch.randn(2000, 1, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ten_steps = flow.sample_actions(state, num_steps=10, noise=noise).flatten()
        one_step = flow.sample_actions(state, num_steps=1, noise=noise).flatten()
        regressed = mse.sample_actions(state[:1]).flatten()
    assert abs(regressed.item()) < 0.15
    assert 0.35 < (ten_steps > 0).float().mean().item() < 0.65
    assert (ten_steps.abs() > 0.5).float().mean().item() > 0.8
    assert one_step.abs().mean().item() < 0.3


def test_normalizer_round_trip_and_constant_features():
    rng = np.random.default_rng(2)
    states = rng.normal(size=(100, 3)).astype(np.float32)
    states[:, 2] = 0.0
    actions = rng.normal(size=(100, 8, 4)).astype(np.float32)
    normalizer = Normalizer.from_dict(Normalizer.from_data(states, actions).to_dict())
    assert normalizer.state_std[2] == 1.0
    np.testing.assert_allclose(
        normalizer.denormalize_action(normalizer.normalize_action(actions)), actions, atol=1e-5
    )


def test_chunk_side_reads_which_way_a_chunk_goes_around_the_ball():
    robot = np.array([0.3, 0.0])
    angles = np.linspace(0.2, 1.6, 8)
    left = 0.3 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    assert chunk_side(robot, left) == "left"
    assert chunk_side(robot, left * [1, -1]) == "right"
    assert (
        chunk_side(robot, np.stack([np.linspace(0.25, -0.2, 8), np.zeros(8)], axis=1)) == "through"
    )


@pytest.fixture(scope="module")
def synthetic_dataset(tmp_path_factory):
    folder = tmp_path_factory.mktemp("learning")
    write_collection(folder / "raw" / "synthetic", episodes_per_scene=6)
    out, _ = build(
        BuildConfig(raw=(folder / "raw" / "synthetic",), out=folder / "synthetic.zarr", mirror=True)
    )
    return folder, out


def test_split_keeps_an_episode_and_its_mirror_together(synthetic_dataset):
    _, dataset = synthetic_dataset
    data = load_dataset(dataset)
    train_rows, val_rows = split_by_episode(data, 0.2, seed=0)
    assert len(train_rows) + len(val_rows) == len(data.states) and len(val_rows) > 0
    episodes = data.episode_of_row()
    train_sources = set(data.episode_source[episodes[train_rows]])
    val_sources = set(data.episode_source[episodes[val_rows]])
    assert not train_sources & val_sources
    batch_states, batch_actions = next(
        ChunkDataset(
            data.states, data.actions, Normalizer.from_data(data.states, data.actions)
        ).batches(64, torch.Generator().manual_seed(0))
    )
    assert batch_states.shape == (64, STATE_DIM) and batch_actions.shape == (64, CHUNK_SIZE, 4)


@pytest.mark.parametrize("policy_type", ["flow", "mse"])
def test_short_training_run_learns_and_loads_in_the_planner(synthetic_dataset, policy_type):
    folder, dataset = synthetic_dataset
    config = TrainConfig(
        dataset=dataset,
        policy_type=policy_type,
        total_steps=300,
        log_interval=50,
        eval_interval=150,
        hidden_dims=(128, 128),
        batch_size=128,
        lr=1e-3,
        device="cpu",
        eval_episodes_per_scene=0,
        showcase=(),
        run_name=f"test-{policy_type}",
        runs_root=folder / "runs",
        num_samples=8,
    )
    run = run_training(config)

    losses = [
        row["train/loss"]
        for row in runlog.read_jsonl(run.path / "metrics.jsonl")
        if "train/loss" in row
    ]
    assert len(losses) == 6
    assert losses[-1] < 0.6 * losses[0]
    summary = runlog.read_json(run.path / "summary.json")
    assert summary["status"] == "finished" and summary["last_step"] == 300
    assert sorted(path.name for path in (run.path / "checkpoints").iterdir()) == [
        "step_000150.pt",
        "step_000300.pt",
    ]
    assert (run.path / "index.html").exists()

    planner = FlowSampler(run.path, num_steps=10, seed=3)
    assert planner.name == policy_type
    state = symmetric_start()
    plan = planner.plan(state)
    assert plan.shape == (CHUNK_SIZE, 3) and np.isfinite(plan).all()
    samples = planner.plan_samples(state, 32)
    assert samples.shape == (32, CHUNK_SIZE, 3)
    planner.reset(seed=3)
    np.testing.assert_allclose(planner.plan(state), plan)
    if policy_type == "mse":
        np.testing.assert_allclose(samples, np.repeat(samples[:1], 32, axis=0), atol=1e-6)
    else:
        assert not np.allclose(planner.plan(state), planner.plan(state))
    image, counts = draw_samples(state, samples, policy_type)
    assert image.ndim == 3 and image.shape[2] == 3 and sum(counts.values()) == 32

    written = run_samples(run.path, [("symmetric wrong_side", None, None, state)], count=4)
    checkpoints = written["starts"][0]["checkpoints"]
    assert [entry["step"] for entry in checkpoints] == [150, 300]
    assert np.array(checkpoints[-1]["samples"]).shape == (4, CHUNK_SIZE, 3)
    assert sum(checkpoints[-1]["sides"].values()) == 4 and written["policy_type"] == policy_type


def test_progression_tiles_every_rollout_in_sync(tmp_path):
    import imageio_ffmpeg

    run = runlog.init(name="progression", config={"video_size": [32, 24]}, root=tmp_path)
    for step, length, caption in [
        (2, 10, "scored in 0.5 s"),
        (4, 15, "missed (60 s)"),
        (6, 8, "scored in 0.4 s"),
    ]:
        run.log_video(
            "rollout/wrong_side_1000",
            [np.full((24, 64, 3), 40 * step, np.uint8)] * length,
            step=step,
            caption=caption,
        )
    outputs = write_run_progressions(run.path)
    assert outputs == [run.path / "progression" / "wrong_side.mp4"]
    assert imageio_ffmpeg.count_frames_and_secs(str(outputs[0]))[0] == 15
    assert next(imageio_ffmpeg.read_frames(str(outputs[0])))["size"] == (64, 48)
    assert tile_label(6000, "scored in 14.2 s") == "step 6,000, scored in 14.2 s"
    assert tile_label(6000, "missed (60 s)") == "step 6,000, missed"
