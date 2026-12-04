"""Offline training CLI. Nothing here imports ROS or opens a robot connection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .flow import FlowModel, flow_loss


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--seed", type=int, default=106)
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.hidden) < 1:
        parser.error("epochs, batch size and hidden size must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    with np.load(args.dataset, allow_pickle=False) as data:
        if int(data["schema_version"]) != 1:
            raise ValueError("unsupported dataset schema")
        width, height = float(data["width"]), float(data["height"])
        train_c = torch.from_numpy(data["train_condition"]).to(args.device)
        train_y = torch.from_numpy(data["train_target"].reshape(-1, 32)).to(args.device)
        val_c = torch.from_numpy(data["val_condition"]).to(args.device)
        val_y = torch.from_numpy(data["val_target"].reshape(-1, 32)).to(args.device)
    for tensor in (train_c, train_y, val_c, val_y):
        if not len(tensor) or not torch.isfinite(tensor).all():
            raise ValueError("empty or nonfinite training data")
    model = FlowModel(args.hidden).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    history, best = [], float("inf")
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(train_c), device=args.device)
        total = 0.0
        for batch in order.split(args.batch_size):
            optimizer.zero_grad()
            loss = flow_loss(model, train_c[batch], train_y[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        model.eval()
        with torch.no_grad():
            validation = float(flow_loss(model, val_c, val_y))
        row = {
            "epoch": epoch + 1,
            "train_loss": total / len(train_c),
            "validation_loss": validation,
        }
        history.append(row)
        print(json.dumps(row))
        if validation < best:
            best = validation
            torch.save(
                {
                    "schema_version": 1,
                    "hidden": args.hidden,
                    "width": width,
                    "height": height,
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "epoch": epoch + 1,
                    "seed": args.seed,
                    "validation_loss": validation,
                },
                output,
            )
    output.with_suffix(".history.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    main()
