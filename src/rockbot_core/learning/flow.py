"""Run a trained checkpoint as a planner the navigator can use, and count how often it falls back to the geometric planner."""

import time

from ..control import checked_plan
from ..field import to_field_state
from ..planners.flow import FlowPlanner as PolicyPlanner
from ..planning import GeometricPlanner


class FlowPlanner:
    def __init__(self, checkpoint, limits, steps=10, seed=106, ball_radius=0.05):
        if (limits.field_width, limits.field_height) != (2.0, 1.5):
            raise ValueError("flow policy requires a centered 2.0 by 1.5 m field")
        self.policy = PolicyPlanner(checkpoint, num_steps=steps, device="cpu", seed=seed)
        self.limits = limits
        self.fallback = GeometricPlanner(limits, ball_radius=ball_radius)
        self.plans = self.fallbacks = 0
        self.last_rejection = ""
        self.last_inference_seconds = 0.0

    def plan(self, state):
        if not state.valid or not state.finite():
            raise ValueError("valid finite state required")
        start = time.perf_counter()
        self.plans += 1

        def propose():
            try:
                return self.policy.plan(to_field_state(state))
            finally:
                self.last_inference_seconds = time.perf_counter() - start

        plan, self.last_rejection = checked_plan(propose, state, self.limits, self.fallback, "flow")
        self.fallbacks += bool(self.last_rejection)
        return plan
