"""Create an untrained checkpoint for checking that everything is connected. Never use it as a performance baseline."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .data import Normalizer
from .features import ACTION_NAMES, STATE_NAMES
from .model import build_policy


def create(path, seed=106):
    torch.manual_seed(seed)
    model = build_policy(
        "flow", state_dim=12, action_dim=4, chunk_size=8, hidden_dims=(32, 32), time_dim=8
    )
    normalizer = Normalizer(np.zeros(12), np.ones(12), np.zeros((8, 4)), np.ones((8, 4)))
    payload = {
        "model": model.state_dict(),
        "normalizer": normalizer.to_dict(),
        "policy_type": "flow",
        "state_dim": 12,
        "action_dim": 4,
        "chunk_size": 8,
        "hidden_dims": [32, 32],
        "time_dim": 8,
        "relative_waypoints": True,
        "state_names": STATE_NAMES,
        "action_names": ACTION_NAMES,
        "flow_num_steps": 10,
        "step": 0,
        "config": {},
        "placeholder": True,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        torch.save(payload, file)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="checkpoints/placeholder-flow.pt")
    args = parser.parse_args()
    print(f"Untrained placeholder: {create(args.output)}")


if __name__ == "__main__":
    main()
