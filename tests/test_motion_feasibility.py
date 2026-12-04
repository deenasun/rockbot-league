import numpy as np

from rockbot_core.field import (
    CHUNK_SIZE,
    CONTROL_DT,
    MAX_ANGULAR,
    WAYPOINT_DT,
    FieldState,
    wrap_angle,
)
from rockbot_core.motion.diff_drive import (
    MAX_WHEEL_SPEED,
    body_twist,
    saturate,
    unicycle_step,
    wheel_speeds,
)
from rockbot_core.planners.interface import Planner
from rockbot_core.runner import Pilot
from rockbot_core.types import Command, Scan


def circle(time, radius=0.4, speed=0.15):
    angle = speed / radius * time
    return np.array([radius * np.sin(angle), -radius * np.cos(angle), wrap_angle(angle)])


def figure_eight(time, size=0.5, period=30.0):
    rate = 2 * np.pi / period
    x = size * np.sin(rate * time)
    y = size / 2 * np.sin(2 * rate * time)
    heading = np.arctan2(size * rate * np.cos(2 * rate * time), size * rate * np.cos(rate * time))
    return np.array([x, y, heading])


class ReferencePlanner(Planner):
    """Return the next CHUNK_SIZE poses of a reference trajectory, the way a planner would."""

    name = "reference"

    def __init__(self, trajectory):
        self.trajectory = trajectory

    def plan(self, state):
        return np.array(
            [self.trajectory(state.time + (k + 1) * WAYPOINT_DT) for k in range(CHUNK_SIZE)]
        )


def track(trajectory, duration):
    """Drive an ideal two-wheeled robot with Pilot, which plans again every PLAN_DT, and return the position error at each step."""
    pilot = Pilot(ReferencePlanner(trajectory))
    pilot.reset()
    pose = trajectory(0.0)
    # The reference is already moving at the start, so start the navigator's speed-up from that speed.
    ahead = trajectory(CONTROL_DT)
    command = (
        np.array([np.hypot(*(ahead[:2] - pose[:2])), wrap_angle(ahead[2] - pose[2])]) / CONTROL_DT
    )
    pilot.navigator.last = Command(*command)
    errors = []
    for step in range(round(duration / CONTROL_DT)):
        time = step * CONTROL_DT
        state = FieldState(time, pose.copy(), command.copy(), np.array([5.0, 5.0]), np.zeros(2))
        command = np.array(pilot.act(state, Scan(time, ()))[0])
        pose = unicycle_step(pose, command[0], command[1], CONTROL_DT)
        errors.append(np.hypot(*(pose[:2] - trajectory(time + CONTROL_DT)[:2])))
    return np.array(errors)


def test_wheel_speeds_round_trip():
    for linear, angular in [(0.1, 0.0), (0.0, 2.0), (-0.15, 1.3), (0.22, -0.5)]:
        left, right = wheel_speeds(linear, angular)
        assert np.allclose(body_twist(left, right), (linear, angular))
    left, right = wheel_speeds(0.0, 1.0)
    assert np.isclose(left, -right)


def test_saturation_keeps_curvature():
    rng = np.random.default_rng(0)
    for _ in range(200):
        linear, angular = rng.uniform(-0.6, 0.6), rng.uniform(-8.0, 8.0)
        saturated_linear, saturated_angular = saturate(linear, angular)
        left, right = wheel_speeds(saturated_linear, saturated_angular)
        assert max(abs(left), abs(right)) <= MAX_WHEEL_SPEED + 1e-9
        assert abs(saturated_angular) <= MAX_ANGULAR + 1e-9
        assert np.isclose(saturated_linear * angular, saturated_angular * linear)
        assert np.sign(saturated_linear) == np.sign(linear)
    assert saturate(0.1, 0.5) == (0.1, 0.5)


def test_pilot_tracks_circle():
    errors = track(circle, 20.0)
    assert errors.max() < 0.03
    assert errors[int(2.0 / CONTROL_DT) :].mean() < 0.01


def test_pilot_tracks_figure_eight():
    errors = track(figure_eight, 30.0)
    assert errors.max() < 0.03
    assert errors[int(2.0 / CONTROL_DT) :].mean() < 0.01
