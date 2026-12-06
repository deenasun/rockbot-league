"""Sample field-coordinate waypoints from a trained flow-matching or MSE model.

FlowSampler("runs/flow-v1") loads the newest checkpoint in that run. Pass a .pt path to load a specific checkpoint. Each checkpoint holds the model weights, the training config, the input normalizer, the names of the features the model was trained on, and whether the model predicts waypoints relative to the robot.

The flow model starts each plan from random noise. That noise comes from a generator seeded by reset(seed), so the same seed and the same states always give the same plans.
"""

import time
from pathlib import Path

import numpy as np
import torch

from rockbot_core.field import FieldState
from rockbot_core.learning.data import Normalizer
from rockbot_core.learning.features import (
    ACTION_NAMES,
    STATE_NAMES,
    action_to_waypoints,
    offsets_to_action,
    state_to_features,
)
from rockbot_core.learning.model import build_policy
from rockbot_core.planners.interface import Planner


def find_checkpoint(path):
    """Return path itself if it is a .pt file. For a run folder, return the newest step_*.pt in it or in its checkpoints/ folder."""
    path = Path(path)
    if path.is_file():
        return path
    folder = path / "checkpoints" if (path / "checkpoints").is_dir() else path
    checkpoints = sorted(folder.glob("step_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"no step_*.pt checkpoints in {folder}")
    return checkpoints[-1]


def load_policy(path, device="cpu"):
    checkpoint = torch.load(find_checkpoint(path), map_location=device, weights_only=True)
    if checkpoint["state_names"] != STATE_NAMES or checkpoint["action_names"] != ACTION_NAMES:
        raise ValueError(f"{path} was trained on other features: {checkpoint['state_names']}")
    if (checkpoint["state_dim"], checkpoint["action_dim"], checkpoint["chunk_size"]) != (12, 4, 8):
        raise ValueError("checkpoint dimensions must be 12 features and eight x/y/cos/sin poses")
    policy = build_policy(
        checkpoint["policy_type"],
        state_dim=checkpoint["state_dim"],
        action_dim=checkpoint["action_dim"],
        chunk_size=checkpoint["chunk_size"],
        hidden_dims=checkpoint["hidden_dims"],
        time_dim=checkpoint["time_dim"],
    )
    policy.load_state_dict(checkpoint["model"])
    policy.to(device).eval()
    normalizer = Normalizer.from_dict(checkpoint["normalizer"])
    if normalizer.state_mean.shape != (12,) or normalizer.action_mean.shape != (8, 4):
        raise ValueError("invalid checkpoint normalizer: shapes differ from the network")
    return policy, normalizer, checkpoint


class FlowSampler(Planner):
    def __init__(self, checkpoint_path, num_steps=10, device="cpu", seed=None, hold_noise=False):
        self.checkpoint_path = find_checkpoint(checkpoint_path)
        self.device = torch.device(device)
        self.policy, self.normalizer, self.checkpoint = load_policy(
            self.checkpoint_path, self.device
        )
        if num_steps < 1:
            raise ValueError("Euler step count must be positive")
        self.num_steps = num_steps
        # Fresh noise every replan can pick a different plan each time (pass left of the ball, then right), which makes the robot dither. Held noise makes nearby states give nearby plans.
        self.hold_noise = hold_noise
        self.name = self.policy.policy_type
        self.reset(seed)

    def reset(self, seed=None):
        super().reset(seed)
        self.generator = torch.Generator().manual_seed(int(self.rng.integers(2**62)))
        self.plan_seconds = []
        self.held_noise = None

    def plan(self, state: FieldState) -> np.ndarray:
        return self.plan_samples(state, 1)[0]

    def plan_samples(self, state: FieldState, count: int) -> np.ndarray:
        features = state_to_features(state)
        return self.sample_features(features, state.ball, state.goal, count)

    def sample_features(self, features: np.ndarray, ball, goal, count=1) -> np.ndarray:
        """Sample field-coordinate waypoints from already encoded model features."""
        start = time.perf_counter()
        states = (
            torch.as_tensor(self.normalizer.normalize_state(features))
            .repeat(count, 1)
            .to(self.device)
        )
        size = self.policy.chunk_size * self.policy.action_dim
        if self.hold_noise:
            if self.held_noise is None or self.held_noise.shape != (count, size):
                self.held_noise = torch.randn(count, size, generator=self.generator)
            noise = self.held_noise.to(self.device)
        else:
            noise = torch.randn(count, size, generator=self.generator).to(self.device)
        with torch.no_grad():
            actions = self.policy.sample_actions(states, num_steps=self.num_steps, noise=noise)
        actions = self.normalizer.denormalize_action(actions.cpu().numpy())
        if self.checkpoint["relative_waypoints"]:
            actions = offsets_to_action(actions, features)
        if not np.isfinite(actions).all():
            raise ValueError("nonfinite learned waypoints")
        waypoints = action_to_waypoints(actions, np.asarray(ball)[:2], goal)
        self.plan_seconds.append(time.perf_counter() - start)
        return waypoints
