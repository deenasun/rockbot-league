"""The Burger's real outline, and how far it reaches into the safety margins around the walls, the goal and the defender.

The Navigator's path check (`rockbot_core.control.validate_trajectory`) and the scripted expert both use these depths. A move that starts inside a margin is still allowed to leave it. Only moving deeper in is rejected.
"""

import numpy as np

from rockbot_core.field import (
    FIELD_LENGTH,
    FIELD_WIDTH,
    GOAL_DEPTH,
    GOAL_WIDTH,
    ROBOT_RADIUS,
)

TOLERANCE = 0.1
WALL_MARGIN = 0.01
DEFENDER_MARGIN = 0.02

# The Burger and its ball guide seen from above, with x pointing forward from the wheel axle: body corners, wheel edges and guide tips.
FOOTPRINT = np.array(
    [
        [-0.102, -0.070],
        [-0.033, -0.089],
        [0.033, -0.089],
        [0.103, -0.077],
        [0.103, 0.077],
        [0.033, 0.089],
        [-0.033, 0.089],
        [-0.102, 0.070],
    ]
)
# The defender has no ball guide, so its body and wheels fit in a circle centered a little behind its axle.
DEFENDER_OFFSET = -0.032
DEFENDER_RADIUS = 0.11
FOOTPRINT_RADIUS = np.max(np.hypot(FOOTPRINT[:, 0], FOOTPRINT[:, 1]))
POSTS = np.array([[FIELD_LENGTH / 2, GOAL_WIDTH / 2], [FIELD_LENGTH / 2, -GOAL_WIDTH / 2]])

# The scripted planner treats the robot as a circle around the axle and measures center-to-center distances.
PLAN_MARGIN = 0.02
DEFENDER_CLEARANCE = 2 * ROBOT_RADIUS + 0.03


def wall_distance(point):
    """Return the distance from point to the nearest wall. The goal opening counts as open space, and its posts act as corners."""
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
    """For planning: how far a circle of ROBOT_RADIUS + margin around point reaches into the walls, or 0 when it is clear."""
    return max(0.0, ROBOT_RADIUS + margin - wall_distance(point))


def corners(pose):
    """Return the corners of the robot's outline in field coordinates, with the robot at pose."""
    cos, sin = np.cos(pose[2]), np.sin(pose[2])
    return np.stack(
        [
            pose[0] + cos * FOOTPRINT[:, 0] - sin * FOOTPRINT[:, 1],
            pose[1] + sin * FOOTPRINT[:, 0] + cos * FOOTPRINT[:, 1],
        ],
        axis=1,
    )


def point_distance(polygon, points):
    """Return the distance from each point to a convex polygon whose corners go counterclockwise. Points inside get a negative distance."""
    points = np.atleast_2d(points)
    edges = np.roll(polygon, -1, axis=0) - polygon
    relative = points[:, None, :] - polygon[None, :, :]
    fraction = np.clip(
        np.sum(relative * edges[None], axis=2) / np.sum(edges**2, axis=1)[None], 0.0, 1.0
    )
    offset = relative - fraction[:, :, None] * edges[None]
    distance = np.min(np.hypot(offset[:, :, 0], offset[:, :, 1]), axis=1)
    inside = np.all(
        edges[None, :, 0] * relative[:, :, 1] - edges[None, :, 1] * relative[:, :, 0] > 0, axis=1
    )
    return np.where(inside, -distance, distance)


def wall_clearance(
    points, goal=None, length=FIELD_LENGTH, width=FIELD_WIDTH, goal_depth=GOAL_DEPTH, overhang=0.0
):
    """Return the smallest gap between the outline's corners and the walls, goal and posts. It is negative where they overlap.

    goal holds the two measured post positions. When it is None, the standard post positions are used.
    `overhang` lets the outline reach that far past the side lines and the far end line, for a field marked with tape rather than walls; the goal end stays strict.
    """
    x, y = points[:, 0], points[:, 1]
    posts = POSTS if goal is None else np.asarray(goal, dtype=np.float64)
    end = float(np.mean(posts[:, 0]))
    low, high = np.sort(posts[:, 1])
    gaps = [
        np.min(width / 2 + overhang - np.abs(y)),
        np.min(x + length / 2 + overhang),
        np.min(point_distance(points, posts)),
    ]
    beside = (y <= low) | (y >= high)
    if np.any(beside):
        gaps.append(np.min(end - x[beside]))
    inside = ~beside & (x > end)
    if np.any(inside):
        gaps.append(min(np.min(y[inside] - low), np.min(high - y[inside])))
        gaps.append(np.min(end + goal_depth - x[inside]))
    return min(gaps)


def footprint_depths(
    pose,
    goal=None,
    defender=None,
    margin=WALL_MARGIN,
    length=FIELD_LENGTH,
    width=FIELD_WIDTH,
    goal_depth=GOAL_DEPTH,
    overhang=0.0,
):
    """Return (wall, defender): how far the outline at pose reaches into the margin around the walls and goal, and into the margin around the defender's circle. Each is 0 when clear.

    The path check on the real robot uses this version.
    """
    points = corners(pose)
    wall = max(0.0, margin - wall_clearance(points, goal, length, width, goal_depth, overhang))
    robot = 0.0
    if defender is not None:
        center = np.asarray(defender, dtype=np.float64)[:2]
        radius = DEFENDER_RADIUS - DEFENDER_OFFSET
        robot = max(0.0, DEFENDER_MARGIN + radius - point_distance(points, center)[0])
    return wall, robot


def depths(pose, defender=None):
    """Return (wall, defender): how far the outline at pose reaches into the margins around the walls and the defender. Each is 0 when clear.

    If the defender's heading is unknown, it is treated as a larger circle around its axle.
    """
    points = None
    wall = 0.0
    if wall_distance(pose) < FOOTPRINT_RADIUS + WALL_MARGIN:
        points = corners(pose)
        wall = max(0.0, WALL_MARGIN - wall_clearance(points))
    robot = 0.0
    if defender is not None:
        center, radius = defender[:2], DEFENDER_RADIUS - DEFENDER_OFFSET
        if len(defender) > 2:
            center = defender[:2] + DEFENDER_OFFSET * np.array(
                [np.cos(defender[2]), np.sin(defender[2])]
            )
            radius = DEFENDER_RADIUS
        if (
            np.hypot(pose[0] - center[0], pose[1] - center[1])
            < FOOTPRINT_RADIUS + radius + DEFENDER_MARGIN
        ):
            points = corners(pose) if points is None else points
            robot = max(0.0, DEFENDER_MARGIN + radius - point_distance(points, center)[0])
    return np.array([wall, robot])
