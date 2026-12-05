"""Evaluate planners by letting them drive in the MuJoCo world, and make the figures logged at each evaluation.

Success is measured with rockbot_core.runner.run_episode on fixed seeds starting at 1000, which keeps them separate from the seeds used to collect training data. The showcase videos and the sampled-plans figure reset the planner's noise to the same seed every time, so across a training run the only thing that changes is the model's weights.

To compare two finished runs on the same seeds:
uv run python -m rockbot_core.learning.evaluation --flow runs/flow-v1 --mse runs/mse-v1 --run-name compare-v1
"""

import importlib.util
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

from rockbot_core import runlog
from rockbot_core.field import (
    BALL_RADIUS,
    FIELD_LENGTH,
    FIELD_WIDTH,
    GOAL_DEPTH,
    GOAL_WIDTH,
    ROBOT_RADIUS,
    FieldState,
    to_ball_goal_frame,
    wrap_angle,
)
from rockbot_core.learning.data import load_dataset, split_by_episode
from rockbot_core.learning.features import has_defender, offsets_to_action
from rockbot_core.planners.flow import FlowSampler, find_checkpoint, load_policy

EVAL_SEED = 1000
SIDE_COLORS = {"left": "#257de0", "right": "#f47230", "through": "#666666"}


def world_available():
    """Return True if the simulation and the episode runner can be imported."""
    for name in (
        "rockbot_core.runner",
        "rockbot_core.sim",
        "rockbot_core.sim.world",
        "rockbot_core.sim.scenes",
    ):
        if importlib.util.find_spec(name) is None:
            return False
    return True


def make_world(cameras=("overhead",), size=(320, 240)):
    if not world_available():
        return None
    from rockbot_core.sim.world import World

    return World(
        scene="wrong_side", seed=EVAL_SEED, cameras=tuple(cameras), render_size=tuple(size)
    )


def scene_list(scenes=()):
    if scenes:
        return list(scenes)
    from rockbot_core.sim.scenes import list_scenes

    return list(list_scenes())


def evaluate_success(world, planner, scenes, episodes, first_seed=EVAL_SEED):
    """Summarize a set of episodes.

    Reports the success rate and average time to score, per scene and overall, plus the share of plans that fell back to the geometric planner and the average planning time.
    """
    from rockbot_core.runner import run_episode

    metrics = {}
    successes, plan_seconds, fallbacks, plans = [], [], [], []
    for scene in scenes:
        results = []
        for seed in range(first_seed, first_seed + episodes):
            world.reset(scene=scene, seed=seed)
            planner.reset(seed=seed)
            results.append(run_episode(world, planner, seed=seed))
            plan_seconds += planner.plan_seconds
        scene_successes = [bool(result["success"]) for result in results]
        metrics[f"eval/{scene}/success_rate"] = float(np.mean(scene_successes))
        score_times = [result["score_time"] for result in results if result["success"]]
        if score_times:
            metrics[f"eval/{scene}/score_time"] = float(np.mean(score_times))
        successes += scene_successes
        fallbacks += [result["fallbacks"] for result in results]
        plans += [result["plans"] for result in results]
    metrics["eval/overall/success_rate"] = float(np.mean(successes))
    metrics["eval/overall/fallback_fraction"] = sum(fallbacks) / max(sum(plans), 1)
    if plan_seconds:
        metrics["eval/overall/plan_ms"] = 1000 * float(np.mean(plan_seconds))
    return metrics


def render_cameras(world, cameras, size):
    return np.concatenate(
        [world.render(camera, width=size[0], height=size[1]) for camera in cameras], axis=1
    )


def film_episode(world, planner, scene, seed, cameras=("overhead",), size=(320, 240)):
    """Run one episode and record a video frame at every control step, with the current waypoints drawn in the scene."""
    from rockbot_core.runner import run_episode

    world.reset(scene=scene, seed=seed)
    planner.reset(seed=seed)
    frames = [render_cameras(world, cameras, size)]

    def on_step(world, state, command, waypoints):
        if waypoints is not None:
            world.set_overlay([waypoints])
        frames.append(render_cameras(world, cameras, size))

    result = run_episode(world, planner, on_step=on_step, seed=seed)
    world.set_overlay([])
    return frames, result


def symmetric_start():
    """A start where going around the ball on the left and on the right are equally good.

    The ball is on the field's center line, and the robot is 0.35 m in front of it, between the ball and the goal, facing the goal. A flow policy should split its sampled plans between the two sides. The robot faces the goal because that is the usual heading in wrong_side starts. Facing the ball is rare in the data.
    """
    return FieldState(
        time=0.0,
        robot=np.array([0.35, 0.0, 0.0]),
        robot_velocity=np.zeros(2),
        ball=np.array([0.0, 0.0]),
        ball_velocity=np.zeros(2),
        defender=None,
    )


def chunk_side(robot_xy, chunk_xy):
    """Say which way a plan goes around the ball: "left", "right", or "through" if a waypoint gets close enough to touch the ball.

    Works in the ball-goal frame, with the ball at the origin, and decides left or right from the angle the plan sweeps around the ball.
    """
    points = np.vstack([robot_xy, chunk_xy])
    if np.min(np.linalg.norm(points, axis=1)) < ROBOT_RADIUS + BALL_RADIUS:
        return "through"
    swept = np.sum(wrap_angle(np.diff(np.arctan2(points[:, 1], points[:, 0]))))
    return "left" if swept > 0 else "right"


def draw_samples(state, samples, title):
    """Draw sampled plans, shape (count, CHUNK_SIZE, 3), from above on a 1.2 m by 0.9 m patch of the field around the robot and the ball.

    Returns the image and how many plans went each way around the ball.
    """
    ball = np.asarray(state.ball)[:2]
    robot = np.asarray(state.robot)
    robot_in_frame = to_ball_goal_frame(robot[:2], ball)
    counts = {"left": 0, "right": 0, "through": 0}

    figure = Figure(figsize=(6.4, 5.0), dpi=100)
    FigureCanvasAgg(figure)
    axes = figure.add_axes([0.02, 0.02, 0.96, 0.86])
    half_length, half_width = FIELD_LENGTH / 2, FIELD_WIDTH / 2
    axes.add_patch(
        Rectangle(
            (-half_length, -half_width),
            FIELD_LENGTH,
            FIELD_WIDTH,
            facecolor="#eef3ea",
            edgecolor="#555555",
        )
    )
    axes.add_patch(
        Rectangle(
            (half_length, -GOAL_WIDTH / 2),
            GOAL_DEPTH,
            GOAL_WIDTH,
            facecolor="#ffffff",
            edgecolor="#555555",
        )
    )
    for chunk in samples:
        side = chunk_side(robot_in_frame, to_ball_goal_frame(chunk[:, :2], ball))
        counts[side] += 1
        path = np.vstack([robot[:2], chunk[:, :2]])
        axes.plot(
            path[:, 0], path[:, 1], color=SIDE_COLORS[side], linewidth=1.2, alpha=0.55, zorder=3
        )
        axes.plot(
            chunk[:, 0],
            chunk[:, 1],
            "o",
            color=SIDE_COLORS[side],
            markersize=2.5,
            alpha=0.7,
            zorder=3,
        )
    axes.add_patch(Circle(ball, BALL_RADIUS, color="#f2a600", zorder=4))
    axes.add_patch(
        Circle(
            robot[:2], ROBOT_RADIUS, facecolor="#191919", edgecolor="#191919", alpha=0.25, zorder=1
        )
    )
    axes.plot(
        [robot[0], robot[0] + 0.12 * np.cos(robot[2])],
        [robot[1], robot[1] + 0.12 * np.sin(robot[2])],
        color="#191919",
        linewidth=2,
        zorder=2,
    )
    if has_defender(state.defender):
        axes.add_patch(
            Circle(
                np.asarray(state.defender)[:2],
                ROBOT_RADIUS,
                facecolor="#ec4647",
                alpha=0.6,
                zorder=1,
            )
        )
    center = (ball + robot[:2]) / 2
    axes.set_xlim(center[0] - 0.6, center[0] + 0.6)
    axes.set_ylim(center[1] - 0.45, center[1] + 0.45)
    axes.set_aspect("equal")
    axes.axis("off")
    figure.suptitle(
        f"{title}: {counts['left']} left, {counts['right']} right, {counts['through']} into the ball",
        fontsize=11,
    )
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())[..., :3].copy()
    return image, counts


def samples_start(world, scene, seed):
    """Return the symmetric start, or the world's start for this scene and seed when a scene is given."""
    if not scene:
        return symmetric_start()
    if world is None:
        raise ValueError(f"the samples start {scene!r} needs the world (rockbot_core.sim)")
    return world.reset(scene=scene, seed=seed)


def evaluate_checkpoint(run, world, checkpoint_path, step, config):
    """Make everything logged at one evaluation: the sampled-plans figure, the success rates and the showcase videos.

    Without the simulation, only the figure is made.
    """
    planner = FlowSampler(checkpoint_path, num_steps=config.flow_num_steps)

    state = samples_start(world, config.samples_scene, config.samples_seed)
    planner.reset(seed=config.samples_seed)
    samples = planner.plan_samples(state, config.num_samples)
    image, counts = draw_samples(state, samples, f"{planner.name} at step {step:,}")
    caption = (
        f"{config.samples_scene} seed {config.samples_seed}"
        if config.samples_scene
        else "symmetric start"
    )
    run.log_image("eval/samples", image, step=step, caption=caption)
    total = sum(counts.values())
    metrics = {f"samples/{side}/fraction": count / total for side, count in counts.items()}
    if world is None:
        run.log(metrics, step=step)
        return metrics

    if config.eval_episodes_per_scene > 0:
        scenes = scene_list(config.eval_scenes)
        metrics.update(
            evaluate_success(
                world, planner, scenes, config.eval_episodes_per_scene, config.eval_seed
            )
        )
    run.log(metrics, step=step)

    for scene, seed in config.showcase:
        frames, result = film_episode(
            world, planner, scene, seed, config.video_cameras, config.video_size
        )
        if result["success"]:
            outcome = f"scored in {result['score_time']:.1f} s"
        else:
            outcome = f"missed ({result['duration']:.0f} s)"
        run.log_video(f"rollout/{scene}_{seed}", frames, step=step, fps=20, caption=outcome)
    return metrics


def mean_position_error(predicted, target):
    """Return the average distance in meters between matching waypoints, over all waypoints and rows."""
    return float(np.linalg.norm(predicted[..., :2] - target[..., :2], axis=-1).mean())


def held_out_check(entries, dataset_path=None):
    """Run the training sanity check from the project proposal: on held-out rows, the flow model with a single sampling step should give about the same answer as the MSE model.

    Each entry is (label, checkpoint, num_steps). The held-out rows are the validation split that the first checkpoint was trained with.
    """
    first = torch.load(find_checkpoint(entries[0][1]), map_location="cpu", weights_only=True)
    data = load_dataset(dataset_path or first["config"]["dataset"])
    _, val_rows = split_by_episode(data, first["config"]["val_fraction"], first["config"]["seed"])
    if len(val_rows) == 0:
        return {}

    targets = data.actions[val_rows]
    predictions, summary = {}, {}
    for label, checkpoint, num_steps in entries:
        policy, normalizer, saved = load_policy(checkpoint)
        states = torch.as_tensor(normalizer.normalize_state(data.states[val_rows]))
        size = policy.chunk_size * policy.action_dim
        noise = torch.randn(len(states), size, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            sampled = policy.sample_actions(states, num_steps=num_steps, noise=noise).numpy()
        actions = normalizer.denormalize_action(sampled)
        if saved["relative_waypoints"]:
            actions = offsets_to_action(actions, data.states[val_rows])
        predictions[label] = actions
        summary[f"final/{label}/position_error"] = mean_position_error(predictions[label], targets)
    if "flow_1" in predictions and "mse" in predictions:
        summary["final/flow_1_vs_mse_distance"] = mean_position_error(
            predictions["flow_1"], predictions["mse"]
        )
    return summary


def final_comparison(world, entries, scenes, episodes, first_seed=EVAL_SEED):
    """Measure how often each (label, checkpoint, num_steps) entry scores when driving in the simulation, on the same scenes and seeds."""
    summary = {}
    for label, checkpoint, num_steps in entries:
        planner = FlowSampler(checkpoint, num_steps=num_steps)
        for key, value in evaluate_success(world, planner, scenes, episodes, first_seed).items():
            summary[key.replace("eval/", f"final/{label}/", 1)] = value
    return summary


def print_comparison(summary):
    labels = sorted({key.split("/")[1] for key in summary if key.count("/") >= 2})
    for label in labels:
        values = {
            key.split("/", 2)[2]: value
            for key, value in summary.items()
            if key.startswith(f"final/{label}/")
        }
        print(
            label
            + ": "
            + ", ".join(f"{name} {value:.3f}" for name, value in sorted(values.items()))
        )
    if "final/flow_1_vs_mse_distance" in summary:
        print(
            f"flow at 1 step vs MSE, mean waypoint distance: {summary['final/flow_1_vs_mse_distance']:.4f} m"
        )


@dataclass
class CompareConfig:
    # A flow checkpoint, or a run folder to use its newest checkpoint.
    flow: Path
    # An MSE checkpoint or run folder, evaluated on the same seeds.
    mse: Path | None = None
    # Sampling steps for the flow model. A second flow entry with a single step is always added.
    flow_num_steps: int = 10
    # Simulated episodes per scene for each entry.
    episodes_per_scene: int = 10
    # Seed of the first evaluation episode.
    eval_seed: int = EVAL_SEED
    # Scenes to evaluate. Leave empty for every scene in scenes/.
    scenes: tuple[str, ...] = ()
    # Dataset for the held-out check. Defaults to the one the flow checkpoint was trained on.
    dataset: Path | None = None
    # Scene of the start used for the sampled-plans figure. Leave empty for the symmetric wrong-side start.
    samples_scene: str = ""
    # Seed of that start.
    samples_seed: int = EVAL_SEED
    # Number of plans drawn in that figure.
    num_samples: int = 32
    # Run folder name for the comparison.
    run_name: str = "compare"
    # Folder that holds all runs.
    runs_root: Path = Path("runs")


def main():
    config = tyro.cli(CompareConfig)
    entries = [
        (f"flow_{config.flow_num_steps}", config.flow, config.flow_num_steps),
        ("flow_1", config.flow, 1),
    ]
    if config.mse is not None:
        entries.append(("mse", config.mse, 1))
    run = runlog.init(
        project="rockbot",
        name=config.run_name,
        root=config.runs_root,
        config={
            **vars(config),
            "entries": [
                [label, str(find_checkpoint(path)), steps] for label, path, steps in entries
            ],
        },
    )

    summary = held_out_check(entries, config.dataset)
    world = make_world()
    state = samples_start(world, config.samples_scene, config.samples_seed)
    for label, checkpoint, num_steps in entries:
        planner = FlowSampler(checkpoint, num_steps=num_steps, seed=config.samples_seed)
        image, _ = draw_samples(state, planner.plan_samples(state, config.num_samples), label)
        run.log_image(f"samples/{label}", image, step=0)
    if world is not None:
        summary.update(
            final_comparison(
                world,
                entries,
                scene_list(config.scenes),
                config.episodes_per_scene,
                config.eval_seed,
            )
        )
    else:
        print("no world yet (rockbot_core.sim, rockbot_core.runner): held-out check only")
    run.summary.update(summary)
    run.finish()
    print_comparison(summary)
    print(f"summary: {run.path / 'summary.json'}")


if __name__ == "__main__":
    main()
