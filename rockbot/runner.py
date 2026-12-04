"""Pilot (planner, then feasibility, then the Kanayama tracker) and the episode loop around it.

The live server's autopilot and policy modes use Pilot directly, and the ROS planner, feasibility and tracker nodes
are its three pieces.
"""

import numpy as np

from rockbot.field import CHUNK_SIZE, CONTROL_DT, EPISODE_TIME, PLAN_DT, POST_GOAL_TIME
from rockbot.motion.feasibility import check_chunk, scan_points
from rockbot.motion.kanayama import KanayamaTracker


class Pilot:
    def __init__(self, planner, use_feasibility=True, tracker=None):
        self.planner = planner
        self.use_feasibility = use_feasibility
        self.tracker = KanayamaTracker() if tracker is None else tracker
        self.reset()

    def reset(self, seed=None):
        self.planner.reset(seed)
        self.plan_time = None
        self.waypoints = None
        self.planned = None
        self.cut = CHUNK_SIZE
        self.plans = 0
        self.feasibility_cuts = 0

    def replan(self, state, scan=None):
        """New chunk from the planner. A chunk the feasibility layer cuts gets one more try; the longer one is kept."""
        planned = np.asarray(self.planner.plan(state), dtype=np.float64)
        waypoints, cut = planned, CHUNK_SIZE
        if self.use_feasibility:
            points = None if scan is None else scan_points(state.robot, scan)
            waypoints, cut = check_chunk(state.robot, planned, state.defender, points)
            if cut < CHUNK_SIZE:
                self.feasibility_cuts += 1
                retry = np.asarray(self.planner.plan(state), dtype=np.float64)
                retry_waypoints, retry_cut = check_chunk(state.robot, retry, state.defender, points)
                if retry_cut > cut:
                    planned, waypoints, cut = retry, retry_waypoints, retry_cut
        self.planned = planned
        self.waypoints = waypoints
        self.cut = cut
        self.plan_time = state.time
        self.plans += 1
        self.tracker.set_chunk(state.robot, waypoints, state.time)

    def act(self, state, scan=None):
        """(v, w) for this control step and the active waypoints. Replans each time PLAN_DT has passed."""
        if self.plan_time is None or not 0.0 <= state.time - self.plan_time < PLAN_DT - CONTROL_DT / 2:
            self.replan(state, scan)
        command = self.tracker.command(state.robot, state.time)
        return command, self.waypoints


def run_episode(world, planner, max_time=EPISODE_TIME, post_goal_time=POST_GOAL_TIME, on_step=None,
                use_feasibility=True, observation_noise=False, seed=None):
    """Drives world from its current state until the goal plus post_goal_time, or max_time without a goal.

    on_step(world, state, command, waypoints) runs after every world.step with the true state after the step and the
    command and waypoints that produced it. The planner is reset with seed, or the world's seed when seed is None.
    """
    pilot = Pilot(planner, use_feasibility=use_feasibility)
    pilot.reset(world.seed if seed is None else seed)
    truth = world.state()
    state = world.observe() if observation_noise else truth
    start_time = truth.time
    previous = np.array(truth.robot[:2], dtype=np.float64)
    path_length = 0.0
    score_time = None
    steps = 0
    while True:
        command, waypoints = pilot.act(state)
        truth = world.step(float(command[0]), float(command[1]))
        state = world.observe() if observation_noise else truth
        steps += 1
        path_length += float(np.hypot(truth.robot[0] - previous[0], truth.robot[1] - previous[1]))
        previous = np.array(truth.robot[:2], dtype=np.float64)
        if on_step is not None:
            on_step(world, truth, command, waypoints)
        elapsed = truth.time - start_time
        if score_time is None and world.scored():
            score_time = elapsed
        if score_time is not None and elapsed >= score_time + post_goal_time - 1e-6:
            break
        if score_time is None and elapsed >= max_time - 1e-6:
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
        "feasibility_cuts": pilot.feasibility_cuts,
        "plans": pilot.plans,
        "scene": getattr(world, "scene_name", None),
        "seed": getattr(world, "seed", None),
    }
