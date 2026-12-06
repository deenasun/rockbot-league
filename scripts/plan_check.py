"""Take one live state from /rockbot/state, sample flow plans for it, and print each segment's speeds and the check it fails.

    python3 scripts/plan_check.py [--config config/field.local.yaml] [--checkpoint models/flow-v1.pt] [--samples 3]
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import rclpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rockbot_core.config import limits_from_config, load_config  # noqa: E402
from rockbot_core.control import validate_trajectory, wrap  # noqa: E402
from rockbot_core.learning.features import state_to_features  # noqa: E402
from rockbot_core.learning.flow import FlowPlanner  # noqa: E402
from rockbot_core.types import Pose2D, Trajectory  # noqa: E402
from rockbot_interfaces.msg import GameState  # noqa: E402
from rockbot_ros.conversions import state_from_msg  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/field.local.yaml")
    parser.add_argument("--checkpoint", default="models/flow-v1.pt")
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    config = load_config(args.config)
    limits = limits_from_config(config)
    planner = FlowPlanner(args.checkpoint, limits, 10, ball_radius=config["ball"]["radius"])

    rclpy.init()
    node = rclpy.create_node("plan_check")
    states = []
    node.create_subscription(GameState, "/rockbot/state", lambda msg: states.append(state_from_msg(msg)), 1)
    while not states or not states[-1].valid:
        rclpy.spin_once(node, timeout_sec=1.0)
    state = states[-1]
    node.destroy_node()
    rclpy.shutdown()

    names = ["robot_x", "robot_y", "cos", "sin", "ball_vx", "ball_vy", "goal_dist", "def_x", "def_y", "def_on", "ball_fx", "ball_fy"]
    print(f"robot {state.robot}")
    print(f"ball {np.round(state.ball, 3)}, ball velocity {np.round(state.ball_velocity, 3)}")
    print(f"goal posts {np.round(np.asarray(state.goal), 3)}, defender {state.defender}")
    print("features (ball-goal frame): " + ", ".join(f"{n} {v:+.2f}" for n, v in zip(names, state_to_features(state))))
    print(f"limits: max_linear {limits.max_linear}, max_angular {limits.max_angular}, wheel separation {limits.wheel_separation}")
    for sample in range(args.samples):
        poses = np.asarray(planner._sample_waypoints(state), float)
        plan = Trajectory(state.stamp, state.robot, tuple(Pose2D(*p) for p in poses), planner="flow", frame=state.frame)
        print(f"\nsample {sample}: {validate_trajectory(plan, state, state.stamp, limits) or 'passes'}")
        previous = plan.start
        for index, p in enumerate(plan.poses, 1):
            dx, dy = p.x - previous.x, p.y - previous.y
            turn = wrap(p.theta - previous.theta)
            mid = previous.theta + turn / 2
            lateral = -math.sin(mid) * dx + math.cos(mid) * dy
            forward = math.cos(mid) * dx + math.sin(mid) * dy
            v, w = forward / plan.dt, turn / plan.dt
            wheel = max(abs(v - w * limits.wheel_separation / 2), abs(v + w * limits.wheel_separation / 2))
            print(f"  {index}: pose ({p.x:+.3f}, {p.y:+.3f}, {p.theta:+.2f})  v {v:+.3f} m/s  w {w:+.2f} rad/s"
                  f"  wheel {wheel:.3f}  sideways {lateral * 100:+.1f} cm")
            previous = p


if __name__ == "__main__":
    main()
