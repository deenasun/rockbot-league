"""Motion math for the TurtleBot Burger, which steers by driving its two wheels at different speeds.

This module converts between the robot's forward speed and turning rate and its two wheel speeds, slows commands down without changing the curve they follow, and moves a pose forward in time. The planner and the kinematic tests share that last step.
"""

import numpy as np

from rockbot_core.field import MAX_ANGULAR, MAX_LINEAR, WHEEL_RADIUS, WHEEL_SEPARATION, wrap_angle

MAX_WHEEL_SPEED = MAX_LINEAR / WHEEL_RADIUS


def wheel_speeds(linear, angular):
    """Return the (left, right) wheel speeds in rad/s for forward speed v and turning rate w."""
    left = (linear - angular * WHEEL_SEPARATION / 2) / WHEEL_RADIUS
    right = (linear + angular * WHEEL_SEPARATION / 2) / WHEEL_RADIUS
    return left, right


def body_twist(left, right):
    linear = WHEEL_RADIUS * (right + left) / 2
    angular = WHEEL_RADIUS * (right - left) / WHEEL_SEPARATION
    return linear, angular


def saturate(linear, angular, limits=None):
    """Scale v and w down by the same factor until neither wheel goes over MAX_WHEEL_SPEED and |w| stays under MAX_ANGULAR.

    Scaling both together keeps the robot on the same curve, just slower. Clipping only one of them would change the curve.
    """
    separation = WHEEL_SEPARATION if limits is None else limits.wheel_separation
    max_linear = MAX_LINEAR if limits is None else limits.max_linear
    max_angular = MAX_ANGULAR if limits is None else limits.max_angular
    scale = max(
        1.0,
        abs(linear - angular * separation / 2) / max_linear,
        abs(linear + angular * separation / 2) / max_linear,
        abs(angular) / max_angular,
    )
    return linear / scale, angular / scale


def unicycle_step(pose, linear, angular, dt):
    """Return the pose after driving at (v, w) for dt seconds. The robot follows an exact circular arc, not a straight-line approximation."""
    x, y, theta = pose
    if abs(angular) < 1e-9:
        x = x + linear * dt * np.cos(theta)
        y = y + linear * dt * np.sin(theta)
    else:
        x = x + linear / angular * (np.sin(theta + angular * dt) - np.sin(theta))
        y = y - linear / angular * (np.cos(theta + angular * dt) - np.cos(theta))
    return np.array([x, y, wrap_angle(theta + angular * dt)])
