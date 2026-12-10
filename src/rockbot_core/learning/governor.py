"""Re-time a plan so the robot's speed changes smoothly and stays capped, keeping the plan's path.

Each replan the flow planner picks one of several sampled plans, and their speeds differ: on Lemon (Dec 9) the robot crawled, then raced, then crawled, and a fast stretch threw the ball out of the V guide.
The governor keeps the chosen plan's path but walks along it at a speed that starts from the robot's current speed, moves toward the plan's own average speed by at most ACCEL per second,
and never exceeds MAX_SPEED, or CARRY_SPEED while the ball sits in the V.

Distance along the path counts turning too: a turn of one radian costs TURN_LENGTH meters, the distance a wheel travels in it, so a plan that turns in place still takes time.
"""

import math

import numpy as np

from ..field import WAYPOINT_DT
from ..geometry import wrap
from .push_model import CONTACT, FRONT_CONE

MAX_SPEED = 0.22  # m/s, the Burger's top speed
CARRY_SPEED = 0.15  # m/s while the ball is in the V; faster pushes bounced it out
ACCEL = 0.3  # m/s per second, the most the speed may change
TURN_LENGTH = 0.08  # meters of path per radian of turning: half the wheel separation


def carrying(robot, ball):
    """Return True if the ball sits in the V guide: against the robot's front, within FRONT_CONE of the nose."""
    offset = np.asarray(ball, float) - (robot.x, robot.y)
    bearing = wrap(math.atan2(offset[1], offset[0]) - robot.theta)
    return float(np.linalg.norm(offset)) <= CONTACT + 0.05 and abs(bearing) <= FRONT_CONE


def retime(start, poses, current_speed, cap, dt=WAYPOINT_DT, accel=ACCEL):
    """Return the same number of poses along the same path, spaced by a smooth, capped speed.

    `start` is the robot's pose, `poses` the plan's (x, y, heading) waypoints, `current_speed` the robot's forward speed now (m/s) and `cap` the top speed.
    """
    path = np.vstack([[start.x, start.y, start.theta], np.asarray(poses, float)])
    steps = np.diff(path, axis=0)
    turns = np.array([wrap(t) for t in steps[:, 2]])
    lengths = np.hypot(steps[:, 0], steps[:, 1]) + TURN_LENGTH * np.abs(turns)
    along = np.concatenate([[0.0], np.cumsum(lengths)])
    total = along[-1]
    if total < 1e-6:
        return np.asarray(poses, float).copy()
    target = min(cap, total / (len(poses) * dt))  # the plan's own average speed, capped
    speed, travelled, out = min(abs(current_speed), cap), 0.0, []
    first = next((step for step in steps if math.hypot(step[0], step[1]) > 1e-6), None)
    if first is not None and (first[0] * math.cos(start.theta) + first[1] * math.sin(start.theta)) * current_speed < 0:
        speed = 0.0  # the plan reverses the robot's direction, so it starts from a stop
    for _ in range(len(poses)):
        step = np.clip(target - speed, -accel * dt, accel * dt)
        new_speed = speed + step
        travelled = min(total, travelled + (speed + new_speed) / 2 * dt)
        speed = new_speed
        out.append(_at(path, turns, along, travelled))
    return np.array(out)


def _at(path, turns, along, distance):
    """The pose `distance` along the path, interpolating position and heading within a segment."""
    i = int(np.clip(np.searchsorted(along, distance, side="right") - 1, 0, len(along) - 2))
    span = along[i + 1] - along[i]
    f = 0.0 if span < 1e-12 else (distance - along[i]) / span
    x, y = path[i, :2] + f * (path[i + 1, :2] - path[i, :2])
    return (x, y, wrap(path[i, 2] + f * turns[i]))
