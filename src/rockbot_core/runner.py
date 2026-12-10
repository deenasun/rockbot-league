"""Run simulated episodes through the same estimator and Navigator that run on the robot."""

import numpy as np

from .control import Navigator, checked_plan
from .field import (
    CONTROL_DT,
    EPISODE_TIME,
    LIDAR_X,
    PLAN_DT,
    POST_GOAL_TIME,
    canonical_goal,
    from_field_state,
    to_field_state,
)
from .lidar import scan_points
from .planning import GeometricPlanner
from .types import Limits, Pose2D, Scan


class Pilot:
    def __init__(self, planner, limits=None):
        self.planner = planner
        self.limits = limits or Limits()
        self.fallback = GeometricPlanner(self.limits)
        self.reset()

    def reset(self, seed=None):
        self.planner.reset(seed)
        self.navigator = Navigator(self.limits, escape=hasattr(self.planner, "see"))  # a planner that sees obstacles gets the navigator that lets it back away from them
        self.plan_time = None
        self.trajectory = self.waypoints = None
        self.plans = self.fallbacks = 0
        self.last_rejection = ""

    def replan(self, state):
        core = from_field_state(state)
        self.plans += 1
        plan, self.last_rejection = checked_plan(
            lambda: self.planner.plan(state), core, self.limits, self.fallback, self.planner.name
        )
        self.fallbacks += bool(self.last_rejection)
        self.trajectory = plan
        self.waypoints = np.array([[p.x, p.y, p.theta] for p in plan.poses])
        self.plan_time = state.time

    def act(self, state, scan=None):
        core = from_field_state(state)
        if scan is not None and not isinstance(scan, Scan):
            points, valid = scan_points(
                scan, 0, 2 * np.pi / len(scan), 0.12, 3.5, Pose2D(LIDAR_X, 0, 0)
            )
            scan = Scan(state.time, points, valid)
        if scan is not None and scan.valid and core.valid and core.finite() and hasattr(self.planner, "see"):
            self.planner.see(scan.points, core.robot, scan.stamp, core.goal)  # a planner that plans around what the LiDAR sees
        if (
            core.valid
            and core.finite()
            and (
                self.plan_time is None
                or not 0 <= state.time - self.plan_time < PLAN_DT - CONTROL_DT / 2
            )
        ):
            self.replan(state)
        command = self.navigator.step(core, self.trajectory, scan, state.time)
        return (command.linear, command.angular), self.waypoints


def run_episode(
    world,
    planner,
    max_time=EPISODE_TIME,
    post_goal_time=POST_GOAL_TIME,
    on_step=None,
    observation_noise=False,
    seed=None,
):
    from .estimation import Estimator

    pilot = Pilot(planner)
    pilot.reset(world.seed if seed is None else seed)
    estimator = Estimator(pilot.limits)
    truth = world.state()
    start_time = truth.time
    previous = np.array(truth.robot[:2])
    previous_wheels = None
    path_length = 0.0
    score_time = None
    steps = 0
    while True:
        observed = world.observe() if observation_noise else truth
        sensors = world.sensors()
        wheels = sensors["wheel_positions"]
        if previous_wheels is None:
            previous_wheels = wheels
        from .motion.diff_drive import body_twist

        v, w = body_twist(*((wheels - previous_wheels) / CONTROL_DT))
        previous_wheels = wheels
        estimator.update_odometry(truth.time, v, w)
        estimator.update_imu(truth.time, float(sensors["imu"][0]))
        estimator.observe(
            truth.time,
            robot=Pose2D(*observed.robot),
            ball=observed.ball,
            goal=canonical_goal(),
            defender=None if observed.defender is None else observed.defender[:2],
        )
        state = to_field_state(estimator.predict(truth.time))
        command, waypoints = pilot.act(state, sensors["scan"])
        truth = world.step(*command)
        steps += 1
        path_length += float(np.linalg.norm(truth.robot[:2] - previous))
        previous = truth.robot[:2].copy()
        if on_step is not None:
            on_step(world, truth, command, waypoints)
        elapsed = truth.time - start_time
        if score_time is None and world.scored():
            score_time = elapsed
        if (score_time is not None and elapsed >= score_time + post_goal_time - 1e-6) or (
            score_time is None and elapsed >= max_time - 1e-6
        ):
            break
    return {
        "success": score_time is not None and score_time <= max_time,
        "score_time": score_time,
        "duration": truth.time - start_time,
        "steps": steps,
        "path_length": path_length,
        "planner": planner.name,
        "side": getattr(planner, "side", None),
        "defender_side": getattr(planner, "defender_side", None),
        "plans": pilot.plans,
        "fallbacks": pilot.fallbacks,
        "fallback_fraction": pilot.fallbacks / max(pilot.plans, 1),
        "last_rejection": pilot.last_rejection,
        "scene": getattr(world, "scene_name", None),
        "seed": getattr(world, "seed", None),
        "observation_source": "noisy simulated poses"
        if observation_noise
        else "simulation truth poses",
    }
