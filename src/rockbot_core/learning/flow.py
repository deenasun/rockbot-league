"""Run a trained checkpoint as a planner the navigator can use, and count how often it falls back to the geometric planner."""

import time

import numpy as np

from ..control import validate_trajectory
from ..planners.flow import FlowSampler
from ..planning import GeometricPlanner
from ..field import WAYPOINT_DT
from ..types import Pose2D, State, Trajectory
from .features import state_to_features
from .push_model import rank


class FlowPlanner:
    def __init__(
        self, checkpoint, limits, steps=10, seed=106, ball_radius=0.05, hold_noise=False, candidates=1
    ):
        if (limits.field_width, limits.field_height) != (2.0, 1.5):
            raise ValueError("flow policy requires a centered 2.0 by 1.5 m field")
        self.sampler = FlowSampler(checkpoint, num_steps=steps, device="cpu", seed=seed, hold_noise=hold_noise)
        self.limits = limits
        self.fallback = GeometricPlanner(limits, ball_radius=ball_radius)
        self.plans = self.fallbacks = 0
        self.last_rejection = ""
        self.last_inference_seconds = 0.0
        # With several candidates, each replan samples that many plans and keeps the one a simple push model says sends the ball closest to the goal (see push_model).
        self.candidates = candidates
        self.previous_poses = None

    def plan(self, state: State) -> Trajectory:
        if not state.valid or not state.finite():
            raise ValueError("valid finite state required")
        self.plans += 1
        rejection = ""
        try:
            samples = np.asarray(self._sample_candidates(state), float)
            if samples.shape[1:] != (8, 3) or not np.isfinite(samples).all():
                raise ValueError("expected eight finite poses")
            order = [0]
            if len(samples) > 1:
                order = rank(state.robot, samples, state.ball, state.goal, WAYPOINT_DT, self.previous_poses)
            # The safety check is the slow part, so check candidates best first and stop at the first that passes.
            for index in order:
                plan = Trajectory(
                    state.stamp,
                    state.robot,
                    tuple(Pose2D(*p) for p in samples[index]),
                    planner="flow",
                    frame=state.frame,
                )
                rejection = validate_trajectory(plan, state, state.stamp, self.limits)
                if not rejection:
                    self.last_rejection = ""
                    self.previous_poses = samples[index]
                    return plan
        except (ValueError, RuntimeError) as exc:
            rejection = str(exc) or type(exc).__name__
        self.last_rejection = rejection
        self.fallbacks += 1
        self.previous_poses = None
        return self.fallback.plan(state)

    def _sample_candidates(self, state):
        start = time.perf_counter()
        try:
            features = state_to_features(state)
            return self.sampler.sample_features(features, state.ball, state.goal, self.candidates)
        finally:
            self.last_inference_seconds = time.perf_counter() - start

    def _sample_waypoints(self, state):
        """One sample, for scripts that look at a single plan."""
        return self._sample_candidates(state)[0]
