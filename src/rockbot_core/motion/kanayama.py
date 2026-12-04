"""The Kanayama controller, which steers the robot back onto a planned path. The real navigator and the simulation share it."""

import math

from ..geometry import wrap


def tracking_twist(pose, reference, linear, angular):
    dx, dy = reference.x - pose.x, reference.y - pose.y
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    ex, ey = c * dx + s * dy, -s * dx + c * dy
    error = wrap(reference.theta - pose.theta)
    return (
        linear * math.cos(error) + 4.0 * ex,
        angular + linear * 300.0 * ey + (abs(linear) * 30.0 + 3.0) * math.sin(error),
    )
