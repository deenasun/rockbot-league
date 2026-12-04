"""Train the flow-matching planner, or the MSE policy it is compared against, on the zarr dataset.

uv run python -m rockbot_core.learning.train --dataset data/dataset/v1.zarr --policy-type flow --run-name flow-v1

Training and validation loss are logged to runs/<run-name>/ with rockbot_core.runlog. At every evaluation the script saves a checkpoint, tests it in the MuJoCo world if the simulation is available, and rewrites the run's index.html dashboard. At the end it compares, on the same seeds, the flow model with flow_num_steps sampling steps, the flow model with one step, and the MSE model if --compare-checkpoint is given.
"""

import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import tyro

from rockbot_core import runlog
from rockbot_core.learning.data import ChunkDataset, Normalizer, load_dataset, split_by_episode
from rockbot_core.learning.evaluation import (
    EVAL_SEED,
    evaluate_checkpoint,
    final_comparison,
    held_out_check,
    make_world,
    mean_position_error,
    print_comparison,
    scene_list,
)
from rockbot_core.learning.features import ACTION_NAMES, STATE_NAMES, action_to_offsets
from rockbot_core.learning.model import PolicyType, build_policy
from rockbot_core.planners.flow import find_checkpoint
from rockbot_core.runlog.dashboard import write_dashboard
from rockbot_core.runlog.run import json_config_value


@dataclass
class TrainConfig:
    # Start from a trained checkpoint, keeping its network shape and normalization.
    init_checkpoint: Path | None = None
    # The zarr dataset written by rockbot_core.data.build_dataset.
    dataset: Path = Path("data/dataset/v1.zarr")
    # Which policy to train: the flow-matching planner, or the MSE policy used for comparison.
    policy_type: PolicyType = "flow"
    # Sampling steps for the flow policy. Ignored for MSE.
    flow_num_steps: int = 10
    # Rows in each training batch.
    batch_size: int = 256
    # AdamW learning rate. It falls to zero along a cosine curve over training.
    lr: float = 3e-4
    # AdamW weight decay.
    weight_decay: float = 0.0
    # Sizes of the MLP's hidden layers.
    hidden_dims: tuple[int, ...] = (512, 512, 512)
    # Size of the sine and cosine encoding of the flow policy's time input.
    time_dim: int = 32
    # Predict waypoints as offsets from where the robot is now, instead of positions in the ball-goal frame.
    relative_waypoints: bool = True
    # Number of training steps.
    total_steps: int = 20_000
    # How often to log the training loss, in steps.
    log_interval: int = 100
    # How often to evaluate, in steps. Each evaluation saves a checkpoint.
    eval_interval: int = 2_000
    # Share of episodes held out for validation. An episode and its mirrored copy are always held out together.
    val_fraction: float = 0.1
    # Simulated episodes per scene at each evaluation. 0 skips them.
    eval_episodes_per_scene: int = 5
    # Seed of the first evaluation episode. Data collection uses seeds below this one.
    eval_seed: int = EVAL_SEED
    # Scenes to evaluate. Leave empty for every scene in scenes/.
    eval_scenes: tuple[str, ...] = ()
    # Episodes to film at each evaluation, as pairs of scene and seed.
    showcase: tuple[tuple[str, int], ...] = (
        ("wrong_side", EVAL_SEED),
        ("defender", EVAL_SEED),
        ("kickoff", EVAL_SEED),
    )
    # Camera views shown side by side in the showcase videos: overhead, onboard, chase or broadcast.
    video_cameras: tuple[str, ...] = ("overhead",)
    # Width and height of each camera view in the videos.
    video_size: tuple[int, int] = (320, 240)
    # Scene of the start used for the sampled-plans figure at each evaluation. Leave empty for the symmetric wrong-side start.
    samples_scene: str = ""
    # Seed of that start.
    samples_seed: int = EVAL_SEED
    # Number of plans drawn in that figure.
    num_samples: int = 32
    # A checkpoint or run, usually the MSE policy, to evaluate on the same seeds at the end.
    compare_checkpoint: Path | None = None
    # On an Apple silicon Mac, mps trains this MLP about three times faster than cpu. Falls back to cpu where mps is not available.
    device: str = "mps"
    # Random seed for the validation split, the starting weights and the batches.
    seed: int = 0
    # Run folder name. Defaults to <policy-type>-<date>-<time>.
    run_name: str | None = None
    # Folder that holds all runs.
    runs_root: Path = Path("runs")
    # Also log the run to wandb. Needs `uv add wandb`.
    wandb: bool = False


def pick_device(name):
    if name == "mps" and not torch.backends.mps.is_available():
        print("mps is not available, training on cpu")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        print("cuda is not available, training on cpu")
        return torch.device("cpu")
    return torch.device(name)


def make_checkpoint(policy, normalizer, config, step):
    return {
        "model": {key: value.detach().cpu() for key, value in policy.state_dict().items()},
        "policy_type": config.policy_type,
        "state_dim": policy.state_dim,
        "action_dim": policy.action_dim,
        "chunk_size": policy.chunk_size,
        "hidden_dims": list(config.hidden_dims),
        "time_dim": config.time_dim,
        "flow_num_steps": config.flow_num_steps,
        "relative_waypoints": config.relative_waypoints,
        "normalizer": normalizer.to_dict(),
        "state_names": STATE_NAMES,
        "action_names": ACTION_NAMES,
        "config": json_config_value(asdict(config)),
        "step": step,
    }


def validation_metrics(policy, val_set, normalizer, config, noise, t):
    """Return the validation loss and the average waypoint error in meters. The loss uses fixed noise and times, so it can be compared from one evaluation to the next."""
    metrics = {}
    targets = normalizer.denormalize_action(val_set.actions.cpu().numpy())
    with torch.no_grad():
        metrics["val/loss"] = policy.compute_loss(
            val_set.states, val_set.actions, noise=noise, t=t
        ).item()
        sampled = policy.sample_actions(
            val_set.states, num_steps=config.flow_num_steps, noise=noise
        )
        metrics["val/position_error"] = mean_position_error(
            normalizer.denormalize_action(sampled.cpu().numpy()), targets
        )
        if config.policy_type == "flow":
            one_step = policy.sample_actions(val_set.states, num_steps=1, noise=noise)
            metrics["val_1step/position_error"] = mean_position_error(
                normalizer.denormalize_action(one_step.cpu().numpy()), targets
            )
    return metrics


def comparison_entries(checkpoint, flow_num_steps):
    policy_type = torch.load(find_checkpoint(checkpoint), map_location="cpu", weights_only=True)[
        "policy_type"
    ]
    if policy_type == "mse":
        return [("mse", checkpoint, 1)]
    return [(f"flow_{flow_num_steps}", checkpoint, flow_num_steps), ("flow_1", checkpoint, 1)]


def initialize_policy(config, states, actions, device):
    """Build a new policy, or load one to fine-tune. When fine-tuning, keep the checkpoint's saved normalization instead of recomputing it."""
    if config.init_checkpoint is not None:
        from rockbot_core.planners.flow import load_policy

        policy, normalizer, saved = load_policy(config.init_checkpoint, device)
        config.policy_type = saved["policy_type"]
        config.hidden_dims = tuple(saved["hidden_dims"])
        config.time_dim = saved["time_dim"]
        config.relative_waypoints = saved["relative_waypoints"]
        return policy, normalizer
    targets = action_to_offsets(actions, states) if config.relative_waypoints else actions
    normalizer = Normalizer.from_data(states, targets)
    return build_policy(
        config.policy_type,
        state_dim=states.shape[1],
        action_dim=actions.shape[2],
        chunk_size=actions.shape[1],
        hidden_dims=config.hidden_dims,
        time_dim=config.time_dim,
    ).to(device), normalizer


def run_training(config):
    if (
        config.total_steps < 1
        or config.eval_interval < 1
        or config.log_interval < 1
        or config.batch_size < 1
    ):
        raise ValueError("training steps, intervals and batch size must be positive")
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = pick_device(config.device)

    data = load_dataset(config.dataset)
    train_rows, val_rows = split_by_episode(data, config.val_fraction, config.seed)
    if len(train_rows) == 0:
        raise ValueError("training split has no rows")
    policy, normalizer = initialize_policy(
        config, data.states[train_rows], data.actions[train_rows], device
    )
    targets = (
        action_to_offsets(data.actions, data.states) if config.relative_waypoints else data.actions
    )
    train_set = ChunkDataset(data.states[train_rows], targets[train_rows], normalizer, device)
    val_set = (
        ChunkDataset(data.states[val_rows], targets[val_rows], normalizer, device)
        if len(val_rows)
        else None
    )
    state_dim, (chunk_size, action_dim) = data.states.shape[1], data.actions.shape[1:]

    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.total_steps)

    world = (
        make_world(config.video_cameras, config.video_size)
        if config.eval_episodes_per_scene > 0
        else None
    )
    if world is None:
        print(
            "no world yet (rockbot_core.sim, rockbot_core.runner): evals log validation and the samples figure only"
        )
    else:
        named = [*config.eval_scenes, *(scene for scene, _ in config.showcase)]
        if config.samples_scene:
            named.append(config.samples_scene)
        unknown = [scene for scene in named if scene not in scene_list()]
        if unknown:
            raise ValueError(f"unknown scenes {unknown}; the scenes are {scene_list()}")

    name = config.run_name or f"{config.policy_type}-{datetime.now():%Y%m%d-%H%M%S}"
    details = {
        "device": str(device),
        "chunk_size": chunk_size,
        "state_dim": state_dim,
        "action_dim": action_dim,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "episodes": len(data.episode_ends),
        "parameters": sum(parameter.numel() for parameter in policy.parameters()),
    }
    run = runlog.init(
        project="rockbot",
        name=name,
        config={**asdict(config), **details},
        root=config.runs_root,
        wandb=config.wandb,
    )
    print(
        f"{name}: {config.policy_type} policy, {details['parameters']:,} parameters, {len(train_rows)} train rows, "
        f"{len(val_rows)} validation rows, on {device}"
    )

    if val_set is not None:
        generator = torch.Generator().manual_seed(config.seed + 1)
        val_noise = torch.randn(len(val_set), chunk_size * action_dim, generator=generator).to(
            device
        )
        val_t = torch.rand(len(val_set), generator=generator).to(device)
    batches = train_set.batches(config.batch_size, torch.Generator().manual_seed(config.seed))
    running_loss = torch.zeros((), device=device)
    running_count = 0
    interval_start = time.perf_counter()
    checkpoint_path = None
    for step in range(1, config.total_steps + 1):
        state, action = next(batches)
        loss = policy.compute_loss(state, action)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        running_loss += loss.detach()
        running_count += 1

        if step % config.log_interval == 0:
            mean_loss = running_loss.item() / running_count
            steps_per_second = running_count / (time.perf_counter() - interval_start)
            run.log(
                {
                    "train/loss": mean_loss,
                    "train/lr": scheduler.get_last_lr()[0],
                    "train/steps_per_second": steps_per_second,
                },
                step=step,
            )
            print(f"step {step:>6} loss {mean_loss:.4f} ({steps_per_second:.0f} steps/s)")
            running_loss.zero_()
            running_count = 0
            interval_start = time.perf_counter()

        if step % config.eval_interval == 0 or step == config.total_steps:
            policy.eval()
            if val_set is not None:
                metrics = validation_metrics(policy, val_set, normalizer, config, val_noise, val_t)
                run.log(metrics, step=step)
                print(
                    f"step {step:>6} "
                    + ", ".join(f"{key} {value:.4f}" for key, value in metrics.items())
                )
            checkpoint_path = run.save_checkpoint(
                make_checkpoint(policy, normalizer, config, step), step
            )
            evaluate_checkpoint(run, world, checkpoint_path, step, config)
            write_dashboard([run.path])
            policy.train()
            interval_start = time.perf_counter()

    entries = comparison_entries(checkpoint_path, config.flow_num_steps)
    if config.compare_checkpoint is not None:
        labels = [label for label, _, _ in entries]
        for label, checkpoint, num_steps in comparison_entries(
            config.compare_checkpoint, config.flow_num_steps
        ):
            entries.append(
                (label + "_compare" if label in labels else label, checkpoint, num_steps)
            )
    summary = held_out_check(entries, config.dataset)
    if world is not None and config.eval_episodes_per_scene > 0:
        summary.update(
            final_comparison(
                world,
                entries,
                scene_list(config.eval_scenes),
                config.eval_episodes_per_scene,
                config.eval_seed,
            )
        )
    run.summary.update(summary)
    print_comparison(summary)
    run.finish()
    print(f"dashboard: {run.path / 'index.html'}")
    return run


def main():
    run_training(tyro.cli(TrainConfig))


if __name__ == "__main__":
    main()
