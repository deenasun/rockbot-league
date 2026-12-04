"""Differential-drive kinematics for the Burger: wheel speeds from a body twist and back, a saturation that keeps
the commanded curvature, and the exact unicycle step the planner and the kinematic tests share."""

import numpy as np

from rockbot_core.field import MAX_ANGULAR, MAX_LINEAR, WHEEL_RADIUS, WHEEL_SEPARATION, wrap_angle

MAX_WHEEL_SPEED = MAX_LINEAR / WHEEL_RADIUS


def wheel_speeds(linear, angular):
    """(left, right) wheel speeds in rad/s for a body twist (v, w)."""
    left = (linear - angular * WHEEL_SEPARATION / 2) / WHEEL_RADIUS
    right = (linear + angular * WHEEL_SEPARATION / 2) / WHEEL_RADIUS
    return left, right


def body_twist(left, right):
    linear = WHEEL_RADIUS * (right + left) / 2
    angular = WHEEL_RADIUS * (right - left) / WHEEL_SEPARATION
    return linear, angular


def saturate(linear, angular, limits=None):
    """Scales v and w by one factor so neither wheel passes MAX_WHEEL_SPEED and |w| stays under MAX_ANGULAR.
    The robot slows down along the same arc instead of having one term clipped."""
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
    """Pose after driving the twist (v, w) for dt seconds, integrated exactly along the arc."""
    x, y, theta = pose
    if abs(angular) < 1e-9:
        x = x + linear * dt * np.cos(theta)
        y = y + linear * dt * np.sin(theta)
    else:
        x = x + linear / angular * (np.sin(theta + angular * dt) - np.sin(theta))
        y = y - linear / angular * (np.cos(theta + angular * dt) - np.cos(theta))
    return np.array([x, y, wrap_angle(theta + angular * dt)])
