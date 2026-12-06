"""Run a trained checkpoint as a planner the navigator can use, and count how often it falls back to the geometric planner."""

import time

import numpy as np

from ..control import validate_trajectory
from ..planners.flow import FlowSampler
from ..planning import GeometricPlanner
from ..types import Pose2D, State, Trajectory
from .features import state_to_features


class FlowPlanner:
    def __init__(self, checkpoint, limits, steps=10, seed=106, ball_radius=0.05, hold_noise=False):
        if (limits.field_width, limits.field_height) != (2.0, 1.5):
            raise ValueError("flow policy requires a centered 2.0 by 1.5 m field")
        self.sampler = FlowSampler(checkpoint, num_steps=steps, device="cpu", seed=seed, hold_noise=hold_noise)
        self.limits = limits
        self.fallback = GeometricPlanner(limits, ball_radius=ball_radius)
        self.plans = self.fallbacks = 0
        self.last_rejection = ""
        self.last_inference_seconds = 0.0

    def plan(self, state: State) -> Trajectory:
        if not state.valid or not state.finite():
            raise ValueError("valid finite state required")
        self.plans += 1
        try:
            poses = np.asarray(self._sample_waypoints(state), float)
            if poses.shape != (8, 3) or not np.isfinite(poses).all():
                raise ValueError("expected eight finite poses")
            plan = Trajectory(
                state.stamp,
                state.robot,
                tuple(Pose2D(*p) for p in poses),
                planner="flow",
                frame=state.frame,
            )
            rejection = validate_trajectory(plan, state, state.stamp, self.limits)
        except (ValueError, RuntimeError) as exc:
            rejection = str(exc) or type(exc).__name__

        self.last_rejection = rejection
        if rejection:
            self.fallbacks += 1
            return self.fallback.plan(state)
        return plan

    def _sample_waypoints(self, state):
        start = time.perf_counter()
        try:
            features = state_to_features(state)
            return self.sampler.sample_features(features, state.ball, state.goal)[0]
        finally:
            self.last_inference_seconds = time.perf_counter() - start
