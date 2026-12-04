"""Load the training zarr into memory, normalize it, and split it into training and validation sets.

rockbot_core.data.build_dataset already cut the episodes into chunks, so each zarr row is one training example.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class Normalizer:
    state_mean: np.ndarray
    state_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray

    @classmethod
    def from_data(cls, states, actions):
        """Compute the mean and standard deviation of every input feature and of every number in the action.

        A feature that never varies in the data is not scaled. Otherwise, dividing by its zero spread would turn any new value it takes into infinity.
        """

        def spread(values):
            std = values.std(axis=0)
            return np.where(std < 1e-4, 1.0, std).astype(np.float32)

        return cls(
            states.mean(axis=0).astype(np.float32),
            spread(states),
            actions.mean(axis=0).astype(np.float32),
            spread(actions),
        )

    def normalize_state(self, state):
        return ((state - self.state_mean) / self.state_std).astype(np.float32)

    def normalize_action(self, action):
        return ((action - self.action_mean) / self.action_std).astype(np.float32)

    def denormalize_action(self, action):
        return action * self.action_std + self.action_mean

    def to_dict(self):
        return {
            name: getattr(self, name).tolist()
            for name in ("state_mean", "state_std", "action_mean", "action_std")
        }

    @classmethod
    def from_dict(cls, values):
        arrays = [
            np.asarray(values[name], dtype=np.float32)
            for name in ("state_mean", "state_std", "action_mean", "action_std")
        ]
        state_mean, state_std, action_mean, action_std = arrays
        if (
            state_mean.ndim != 1
            or state_std.shape != state_mean.shape
            or action_std.shape != action_mean.shape
            or not all(np.isfinite(a).all() for a in arrays)
            or np.any(state_std <= 0)
            or np.any(action_std <= 0)
        ):
            raise ValueError("invalid checkpoint normalizer")
        return cls(*arrays)


@dataclass
class EpisodeData:
    states: np.ndarray
    actions: np.ndarray
    episode_ends: np.ndarray
    episode_scene: np.ndarray
    episode_source: np.ndarray
    episode_mirrored: np.ndarray
    attrs: dict

    def episode_of_row(self):
        return np.searchsorted(self.episode_ends, np.arange(len(self.states)), side="right")


def load_dataset(path):
    import zarr

    root = zarr.open_group(str(Path(path)), mode="r")
    from .features import ACTION_NAMES, STATE_NAMES

    if (
        root.attrs.get("state_names") != STATE_NAMES
        or root.attrs.get("action_names") != ACTION_NAMES
    ):
        raise ValueError("dataset features do not match policy")
    return EpisodeData(
        states=np.asarray(root["data/state"][:], dtype=np.float32),
        actions=np.asarray(root["data/action"][:], dtype=np.float32),
        episode_ends=np.asarray(root["meta/episode_ends"][:], dtype=np.int64),
        episode_scene=np.asarray(root["meta/episode_scene"][:]),
        episode_source=np.asarray(root["meta/episode_source"][:]),
        episode_mirrored=np.asarray(root["meta/episode_mirrored"][:]),
        attrs=dict(root.attrs),
    )


def split_by_episode(data, val_fraction, seed):
    """Split the rows into training and validation by episode. An episode and its mirrored copy always end up on the same side, so validation never sees a flipped copy of a training episode."""
    if not 0 <= val_fraction < 1:
        raise ValueError("validation fraction must be in [0,1)")
    sources = np.unique(data.episode_source)
    rng = np.random.default_rng(seed)
    shuffled = sources[rng.permutation(len(sources))]
    val_count = round(val_fraction * len(sources))
    if val_fraction > 0 and len(sources) > 1:
        val_count = min(max(val_count, 1), len(sources) - 1)
    val_sources = set(shuffled[:val_count].tolist())

    row_is_val = np.array(
        [data.episode_source[episode] in val_sources for episode in data.episode_of_row()],
        dtype=bool,
    )
    return np.flatnonzero(~row_is_val), np.flatnonzero(row_is_val)


class ChunkDataset(Dataset):
    """The normalized rows, each a state and its action chunk, stored as tensors on one device."""

    def __init__(self, states, actions, normalizer, device="cpu"):
        self.states = torch.as_tensor(normalizer.normalize_state(states), device=device)
        self.actions = torch.as_tensor(normalizer.normalize_action(actions), device=device)

    def __len__(self):
        return len(self.states)

    def __getitem__(self, index):
        return self.states[index], self.actions[index]

    def batches(self, batch_size, generator):
        """Yield shuffled batches forever, reshuffling after each pass through the data."""
        batch_size = min(batch_size, len(self))
        while True:
            order = torch.randperm(len(self), generator=generator).to(self.states.device)
            for start in range(0, len(self) - batch_size + 1, batch_size):
                yield self[order[start : start + batch_size]]
