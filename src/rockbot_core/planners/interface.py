"""The interface every planner implements: scripted, flow, MSE, and later the language model.

plan() takes a FieldState and returns the next CHUNK_SIZE waypoints, WAYPOINT_DT seconds apart. The result is an array of shape (CHUNK_SIZE, 3) holding x, y and heading in field coordinates. The first waypoint is where the robot should be WAYPOINT_DT seconds after state.time.
"""

import numpy as np

from rockbot_core.field import CHUNK_SIZE, FieldState


class Planner:
    name = "base"

    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def plan(self, state: FieldState) -> np.ndarray:
        raise NotImplementedError

    def plan_samples(self, state: FieldState, count: int) -> np.ndarray:
        """Return several candidate plans, shape (count, CHUNK_SIZE, 3). A planner without randomness returns the same plan count times."""
        return np.repeat(self.plan(state)[None], count, axis=0)


def hold_position(state: FieldState) -> np.ndarray:
    return np.repeat(np.asarray(state.robot, dtype=np.float64)[None], CHUNK_SIZE, axis=0)
