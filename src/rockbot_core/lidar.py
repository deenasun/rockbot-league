"""Turn LiDAR scans into points. This lives outside ROS so the handling of bad readings can be tested."""

import math

import numpy as np


DEAD_FRACTION = 0.75  # a scan with more than this share of no-return beams is a dead sensor, not a clear path


def scan_points(ranges, angle_min, angle_increment, range_min, range_max, laser_in_base):
    values = (
        angle_min,
        angle_increment,
        range_min,
        range_max,
        laser_in_base.x,
        laser_in_base.y,
        laser_in_base.theta,
    )
    if (
        not all(math.isfinite(v) for v in values)
        or range_min < 0
        or range_max <= range_min
        or abs(angle_increment) < 1e-8
        or len(ranges) < 30
        or abs(angle_increment) * len(ranges) < 2 * math.pi - 0.2
    ):
        return (), False
    ranges = np.asarray(ranges, float)
    # The TurtleBot LiDAR reports no return as nan: nothing within range that way, which is clear space. Only a scan that is nearly all nan is a dead sensor.
    # The field walls sit below the LiDAR, so in the lab (Dec 9) 28% of beams found nothing, and the old 25% limit threw out nearly every scan and stopped the robot.
    no_return = np.isnan(ranges)
    if np.mean(no_return) > DEAD_FRACTION:
        return (), False
    ranges[no_return] = np.inf
    finite_hits = np.isfinite(ranges) & (ranges >= range_min) & (ranges <= range_max)
    usable = finite_hits | np.isposinf(ranges)
    # Reject the scan if anything is closer than the sensor can measure, since that could be an obstacle touching it. A few missing readings are fine, but not more than 10%.
    if (
        np.isneginf(ranges).any()
        or np.mean(usable) < 0.9
        or np.any(np.isfinite(ranges) & (ranges < range_min))
    ):
        return (), False
    angles = angle_min + np.arange(len(ranges)) * angle_increment + laser_in_base.theta
    xy = np.column_stack(
        [
            ranges[finite_hits] * np.cos(angles[finite_hits]) + laser_in_base.x,
            ranges[finite_hits] * np.sin(angles[finite_hits]) + laser_in_base.y,
        ]
    )
    return tuple(map(tuple, xy)), True
