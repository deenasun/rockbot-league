"""Feasibility layer: checks each pair of adjacent waypoints (the robot's pose first) against the Burger's speed and
turn-rate limits, then sweeps the robot's real footprint along the segment and checks it against the walls, the goal
posts, the defender and optionally lidar points. The chunk is cut at the first bad segment and the last good waypoint
is held for the rest.

A segment that starts inside a margin may still move out of it: it only fails if it goes deeper.
"""

import numpy as np

from rockbot.field import (FIELD_LENGTH, FIELD_WIDTH, GOAL_DEPTH, GOAL_WIDTH, MAX_ANGULAR, MAX_LINEAR, ROBOT_RADIUS,
                           WAYPOINT_DT, wrap_angle)

TOLERANCE = 0.1
WALL_MARGIN = 0.01
DEFENDER_MARGIN = 0.02
SCAN_MARGIN = 0.02
SAMPLE_SPACING = 0.01
SAMPLE_TURN = 0.1

# the Burger and its ball guide seen from above, x forward from the wheel axle: hull corners, wheel edges, guide tips
FOOTPRINT = np.array([[-0.102, -0.070], [-0.033, -0.089], [0.033, -0.089], [0.103, -0.077],
                      [0.103, 0.077], [0.033, 0.089], [-0.033, 0.089], [-0.102, 0.070]])
# the defender has no guide: its hull and wheels fit in a circle around a point behind its axle
DEFENDER_OFFSET = -0.032
DEFENDER_RADIUS = 0.11
FOOTPRINT_RADIUS = np.max(np.hypot(FOOTPRINT[:, 0], FOOTPRINT[:, 1]))
POSTS = np.array([[FIELD_LENGTH / 2, GOAL_WIDTH / 2], [FIELD_LENGTH / 2, -GOAL_WIDTH / 2]])

# the scripted planner plans with a circle around the axle and center-to-center distances
PLAN_MARGIN = 0.02
DEFENDER_CLEARANCE = 2 * ROBOT_RADIUS + 0.03


def wall_distance(point):
    """Distance from point to the nearest wall. The goal mouth is open and its posts are corners."""
    x, y = point[0], point[1]
    end = FIELD_LENGTH / 2
    mouth = GOAL_WIDTH / 2
    distance = min(FIELD_WIDTH / 2 - abs(y), x + end)
    if abs(y) >= mouth:
        return min(distance, end - x)
    if x <= end:
        return min(distance, np.hypot(end - x, mouth - abs(y)))
    return min(distance, mouth - abs(y), end + GOAL_DEPTH - x)


def wall_depth(point, margin=PLAN_MARGIN):
    """How far a circle of ROBOT_RADIUS + margin around point reaches into the walls, 0 when clear (for planning)."""
    return max(0.0, ROBOT_RADIUS + margin - wall_distance(point))


def corners(pose):
    """The footprint's corners in the field frame with the robot at pose."""
    cos, sin = np.cos(pose[2]), np.sin(pose[2])
    return np.stack([pose[0] + cos * FOOTPRINT[:, 0] - sin * FOOTPRINT[:, 1],
                     pose[1] + sin * FOOTPRINT[:, 0] + cos * FOOTPRINT[:, 1]], axis=1)


def point_distance(polygon, points):
    """Distance from each point to a convex polygon with counterclockwise corners, negative inside it."""
    points = np.atleast_2d(points)
    edges = np.roll(polygon, -1, axis=0) - polygon
    relative = points[:, None, :] - polygon[None, :, :]
    fraction = np.clip(np.sum(relative * edges[None], axis=2) / np.sum(edges ** 2, axis=1)[None], 0.0, 1.0)
    offset = relative - fraction[:, :, None] * edges[None]
    distance = np.min(np.hypot(offset[:, :, 0], offset[:, :, 1]), axis=1)
    inside = np.all(edges[None, :, 0] * relative[:, :, 1] - edges[None, :, 1] * relative[:, :, 0] > 0, axis=1)
    return np.where(inside, -distance, distance)


def wall_clearance(points):
    """Smallest gap between the footprint corners and the walls, the goal and its posts, negative where they overlap."""
    x, y = points[:, 0], points[:, 1]
    end = FIELD_LENGTH / 2
    mouth = GOAL_WIDTH / 2
    gaps = [np.min(FIELD_WIDTH / 2 - np.abs(y)), np.min(x + end), np.min(point_distance(points, POSTS))]
    beside = np.abs(y) >= mouth
    if np.any(beside):
        gaps.append(np.min(end - x[beside]))
    inside = ~beside & (x > end)
    if np.any(inside):
        gaps.append(np.min(mouth - np.abs(y[inside])))
        gaps.append(np.min(end + GOAL_DEPTH - x[inside]))
    return min(gaps)


def depths(pose, defender=None, scan_points=None):
    """How far the footprint at pose reaches into the margins around the walls, the defender and the lidar points,
    each 0 when clear. A defender without a heading is taken as a larger circle around its axle."""
    points = None
    wall = 0.0
    if wall_distance(pose) < FOOTPRINT_RADIUS + WALL_MARGIN:
        points = corners(pose)
        wall = max(0.0, WALL_MARGIN - wall_clearance(points))
    robot = 0.0
    if defender is not None:
        center, radius = defender[:2], DEFENDER_RADIUS - DEFENDER_OFFSET
        if len(defender) > 2:
            center = defender[:2] + DEFENDER_OFFSET * np.array([np.cos(defender[2]), np.sin(defender[2])])
            radius = DEFENDER_RADIUS
        if np.hypot(pose[0] - center[0], pose[1] - center[1]) < FOOTPRINT_RADIUS + radius + DEFENDER_MARGIN:
            points = corners(pose) if points is None else points
            robot = max(0.0, DEFENDER_MARGIN + radius - point_distance(points, center)[0])
    scan = 0.0
    if scan_points is not None and len(scan_points) > 0:
        points = corners(pose) if points is None else points
        scan = max(0.0, SCAN_MARGIN - np.min(point_distance(points, scan_points)))
    return np.array([wall, robot, scan])


def segment_ok(start, end, defender=None, scan_points=None, tolerance=TOLERANCE):
    distance = np.hypot(end[0] - start[0], end[1] - start[1])
    turn = wrap_angle(end[2] - start[2])
    if distance / WAYPOINT_DT > MAX_LINEAR * (1 + tolerance) or abs(turn) / WAYPOINT_DT > MAX_ANGULAR * (1 + tolerance):
        return False
    start_depths = depths(start, defender, scan_points)
    count = max(int(np.ceil(distance / SAMPLE_SPACING)), int(np.ceil(abs(turn) / SAMPLE_TURN)), 1)
    for index in range(1, count + 1):
        fraction = index / count
        pose = np.array([start[0] + fraction * (end[0] - start[0]), start[1] + fraction * (end[1] - start[1]),
                         start[2] + fraction * turn])
        if np.any(depths(pose, defender, scan_points) > start_depths + 1e-3):
            return False
    return True


def check_chunk(start_pose, waypoints, defender=None, scan_points=None, tolerance=TOLERANCE):
    """Returns (checked waypoints, cut). cut is the index of the first rejected waypoint, len(waypoints) if none was;
    from cut on every waypoint is the last good one (the start pose when cut is 0)."""
    checked = np.array(waypoints, dtype=np.float64)
    previous = np.asarray(start_pose, dtype=np.float64)[:3]
    if defender is not None:
        defender = np.asarray(defender, dtype=np.float64)
    for index in range(len(checked)):
        if not segment_ok(previous, checked[index], defender, scan_points, tolerance):
            checked[index:] = previous
            return checked, index
        previous = checked[index]
    return checked, len(checked)


def scan_points(pose, ranges, min_range=0.12, max_range=3.5, offset=-0.032):
    """Field-frame points from a scan taken with the robot at pose, beam i at 360 i / len(ranges) degrees
    counterclockwise from the heading. The lidar sits offset meters along the robot's x from the wheel axle."""
    ranges = np.asarray(ranges, dtype=np.float64)
    x = pose[0] + offset * np.cos(pose[2])
    y = pose[1] + offset * np.sin(pose[2])
    angles = pose[2] + 2 * np.pi * np.arange(len(ranges)) / len(ranges)
    valid = np.isfinite(ranges) & (ranges > min_range) & (ranges < max_range)
    return np.stack([x + ranges[valid] * np.cos(angles[valid]), y + ranges[valid] * np.sin(angles[valid])], axis=1)
