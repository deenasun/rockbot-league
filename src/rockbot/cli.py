"""Local tools: synthetic demo, replay, calibration, dataset prep and evaluation."""

import argparse
import importlib.util
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from .config import limits_from_config, load_config
from .control import Navigator, validate_trajectory
from .dataset import EpisodeWriter, prepare_dataset, read_episode
from .evaluation import goal_crossed, saved_starts, summarize_results
from .geometry import integrate
from .planning import GeometricPlanner
from .types import Limits, Pose2D, Scan, State


def demo(output, seconds):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be positive and finite")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    limits = Limits()
    planner, navigator = GeometricPlanner(limits), Navigator(limits)
    robot, ball = Pose2D(0.5, 1, 0), np.array([1.0, 1.0])
    velocity = (0.0, 0.0)
    goal = ((1.8, 0.7), (1.8, 1.3))
    path, scored, plan = [], False, None
    with EpisodeWriter(
        out / "episode.jsonl",
        {
            "synthetic": True,
            "field_width": 2.0,
            "field_height": 2.0,
            "description": "toy kinematics; not physical evidence",
        },
    ) as writer:
        for i in range(int(seconds / 0.05)):
            now = round(i * 0.05, 6)
            state = State(now, robot, tuple(ball), velocity, goal)
            if i % 4 == 0:
                plan = planner.plan(state)
            command = navigator.step(state, plan, Scan(now, ()), now)
            if i % 2 == 0:
                writer.append(state, command, now)
            path.append((robot.x, robot.y))
            new_robot = integrate(robot, command.linear, command.angular, 0.05)
            old_ball = ball.copy()
            # Deliberately simple contact model to exercise the software pipeline.
            relative = ball - np.array([new_robot.x, new_robot.y])
            if (
                np.linalg.norm(relative) < 0.18
                and np.dot(relative, [math.cos(robot.theta), math.sin(robot.theta)]) > 0
            ):
                ball += np.array([new_robot.x - robot.x, new_robot.y - robot.y])
            velocity = tuple((ball - old_ball) / 0.05)
            robot = new_robot
            if goal_crossed(old_ball, ball, goal):
                scored = True
                break
        writer.finish("success" if scored else "unknown")
    points = " ".join(f"{30 + x * 250:.2f},{530 - y * 250:.2f}" for x, y in path)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="560" height="600" viewBox="0 0 560 600">
<rect width="560" height="600" fill="#10232c"/><rect x="30" y="30" width="500" height="500" fill="#244f43" stroke="white"/>
<polyline points="{points}" fill="none" stroke="#68d6ff" stroke-width="4"/>
<path d="M480 205V355" stroke="#ffdf6e" stroke-width="5"/>
<circle cx="{30 + ball[0] * 250}" cy="{530 - ball[1] * 250}" r="9" fill="#ff9c54"/>
<text x="30" y="565" fill="white" font-family="sans-serif" font-size="16">Toy kinematic replay — not a hardware result</text></svg>'''
    (out / "trajectory.svg").write_text(svg)
    return {
        "synthetic": True,
        "scored_in_toy_model": scored,
        "elapsed_s": now,
        "episode": str(out / "episode.jsonl"),
        "plot": str(out / "trajectory.svg"),
    }


def calibrate(args):
    cfg = load_config(args.config)
    board = (args.cols, args.rows)
    if min(board) < 2 or args.square <= 0:
        raise ValueError("invalid checkerboard dimensions")
    grid = np.zeros((board[0] * board[1], 3), np.float32)
    grid[:, :2] = np.mgrid[0 : board[0], 0 : board[1]].T.reshape(-1, 2) * args.square
    objects, corners, size = [], [], None
    for path in sorted(Path(args.images).glob("*")):
        image = cv2.imread(str(path))
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        current_size = gray.shape[::-1]
        if size is not None and size != current_size:
            raise ValueError("all calibration images must have the same resolution")
        size = current_size
        ok, found = cv2.findChessboardCornersSB(gray, board)
        if ok:
            objects.append(grid.copy())
            corners.append(found)
    if len(corners) < 8:
        raise ValueError("need at least eight usable checkerboard images at varied positions/tilts")
    rms, k, d, _, _ = cv2.calibrateCamera(objects, corners, size, None, None)
    cfg["camera"] = {
        "matrix": k.tolist(),
        "distortion": d.ravel().tolist(),
        "image_size": list(size),
    }
    Path(args.output).write_text(yaml.safe_dump(cfg, sort_keys=False))
    return {"images_used": len(corners), "rms_pixels": rms, "output": args.output}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="toy kinematic pipeline; no ROS or hardware")
    p.add_argument("--output", default="data/demo")
    p.add_argument("--seconds", type=float, default=20.0)
    p = sub.add_parser("replay", help="validate baseline plans against a recorded episode")
    p.add_argument("episode")
    p.add_argument("--config", default="config/field.yaml")
    p = sub.add_parser("starts")
    p.add_argument("--output", default="config/evaluation_starts.json")
    p.add_argument("--seed", type=int, default=106)
    p.add_argument("--config", default="config/field.yaml")
    p = sub.add_parser("prepare")
    p.add_argument("episodes", nargs="+")
    p.add_argument("--output", required=True)
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--seed", type=int, default=106)
    p.add_argument("--config", default="config/field.yaml")
    p = sub.add_parser("evaluate", help="summarize a JSON array of saved-start results")
    p.add_argument("results")
    p.add_argument("--starts", default="config/evaluation_starts.json")
    p = sub.add_parser("calibrate")
    p.add_argument("images")
    p.add_argument("--cols", type=int, default=7)
    p.add_argument("--rows", type=int, default=6)
    p.add_argument("--square", type=float, default=0.025)
    p.add_argument("--config", default="config/field.yaml")
    p.add_argument("--output", required=True)
    p = sub.add_parser("perceive")
    p.add_argument("image")
    p.add_argument("--config", default="config/field.yaml")
    p = sub.add_parser("benchmark")
    p.add_argument("checkpoint")
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--config", default="config/field.yaml")
    sub.add_parser("doctor")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            result = demo(args.output, args.seconds)
        elif args.command == "doctor":
            result = {
                "python": sys.executable,
                "venv": sys.prefix != sys.base_prefix,
                "opencv": cv2.__version__,
                "numpy": np.__version__,
                "ros_available": importlib.util.find_spec("rclpy") is not None,
                "torch_available": importlib.util.find_spec("torch") is not None,
            }
        elif args.command == "evaluate":
            expected = [s["id"] for s in json.loads(Path(args.starts).read_text())["starts"]]
            result = summarize_results(json.loads(Path(args.results).read_text()), expected)
        elif args.command == "calibrate":
            result = calibrate(args)
        else:
            cfg = load_config(args.config)
            limits = limits_from_config(cfg)
            if args.command == "replay":
                planner = GeometricPlanner(limits, ball_radius=cfg["ball"]["radius"])
                states = read_episode(args.episode)["states"]
                valid = sum(
                    not validate_trajectory(planner.plan(s), s, s.stamp, limits)
                    for s in states
                    if s.valid and s.finite()
                )
                result = {
                    "samples": len(states),
                    "valid_plans": valid,
                    "note": "geometry only; no recorded scan collision check",
                }
            elif args.command == "starts":
                result = saved_starts(
                    args.seed, width=limits.field_width, height=limits.field_height
                )
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
                result = {"starts": 20, "output": args.output, "seed": args.seed}
            elif args.command == "prepare":
                result = prepare_dataset(
                    args.episodes,
                    args.output,
                    limits.field_width,
                    limits.field_height,
                    args.seed,
                    args.mirror,
                )
            elif args.command == "perceive":
                from .perception import Tracker

                image = cv2.imread(args.image)
                if image is None:
                    raise ValueError("could not read image")
                result = asdict(Tracker(cfg).update(image, 0.0))
            elif args.command == "benchmark":
                if args.runs < 1:
                    raise ValueError("runs must be positive")
                import torch

                from .learning.flow import FlowPlanner

                torch.set_num_threads(1)
                planner = FlowPlanner(
                    args.checkpoint, limits, args.steps, ball_radius=cfg["ball"]["radius"]
                )
                s = State(0.0, Pose2D(0.5, 1, 0), (1, 1), (0, 0), ((1.8, 0.7), (1.8, 1.3)))
                for _ in range(5):
                    planner.plan(s)
                elapsed, fallback = [], 0
                for _ in range(args.runs):
                    start = time.perf_counter()
                    plan = planner.plan(s)
                    elapsed.append(time.perf_counter() - start)
                    fallback += plan.planner != "flow"
                result = {
                    "runs": args.runs,
                    "p50_ms": float(np.median(elapsed) * 1000),
                    "p95_ms": float(np.quantile(elapsed, 0.95) * 1000),
                    "max_ms": max(elapsed) * 1000,
                    "fallback_fraction": fallback / args.runs,
                    "deadline_misses": sum(t > 0.2 for t in elapsed),
                }
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, ImportError) as exc:
        parser.exit(2, f"rockbot: {exc}\n")


if __name__ == "__main__":
    main()
