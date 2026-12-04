"""One interface for every planner (scripted, flow, mse, and later the language model).

plan() reads a FieldState and returns the next CHUNK_SIZE waypoints, spaced WAYPOINT_DT apart,
as an array of shape (CHUNK_SIZE, 3) holding x, y, theta in the field frame.
The first waypoint is where the robot should be WAYPOINT_DT seconds from state.time.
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
        """Several candidate chunks, shape (count, CHUNK_SIZE, 3). Deterministic planners repeat one."""
        return np.repeat(self.plan(state)[None], count, axis=0)


def hold_position(state: FieldState) -> np.ndarray:
    return np.repeat(np.asarray(state.robot, dtype=np.float64)[None], CHUNK_SIZE, axis=0)
