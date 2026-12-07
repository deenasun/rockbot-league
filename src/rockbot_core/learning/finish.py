"""Finish a goal: once the robot has the ball near the mouth, push it in along a slow arc until the whole ball is FINISH_MARGIN past the line, then stop.

The sim's expert aimed exactly where the whole ball has crossed (the line plus one ball radius) and braked the moment it got there, so flow-v1 learned to stop at the edge.
On Lemon a centimeter of estimate error then reads as a ball on the line. This rule takes the last stretch away from the model and drives a margin past the edge.
"""

import math

import numpy as np

from ..field import BALL_RADIUS, WAYPOINT_DT
from ..geometry import integrate, wrap
from .push_model import CONTACT, SLIP_BEARING, SUBSTEPS, push
FINISH_MARGIN = 0.03  # the ball's back edge ends this far past the goal line; more would press the ball into the 15 cm deep net
FINISH_DEPTH = BALL_RADIUS + FINISH_MARGIN  # ball center depth past the line that counts as finished
STOP_DEPTH = FINISH_DEPTH + 0.01  # where the push stops, a centimeter past finished so estimate jitter does not restart it
FINISH_RANGE = 0.20  # the rule can take over once the ball center is this close to the line; 2 s at FINISH_SPEED is 24 cm
FINISH_SPEED = 0.12  # m/s, slow enough that the ball stays on the guide
MAX_TURN_RATE = 1.2  # rad/s, the sharpest arc tried
PUSH_BEARING = math.radians(40)  # the rule only counts on pushing a ball this close to the nose; past 45 degrees a ball slid off the paper guide on Lemon
TURN_FIRST = math.radians(15)  # a ball further off the nose than this also gets turn-in-place-first candidates
POST_INSET = BALL_RADIUS + 0.03  # aim at least this far inside each post


def mouth(goal):
    """Return the goal's center, a unit vector along its line, a unit vector into the goal and its width."""
    posts = np.asarray(goal, float)
    center = posts.mean(axis=0)
    tangent = posts[1] - posts[0]
    width = float(np.linalg.norm(tangent))
    tangent = tangent / width
    normal = np.array([tangent[1], -tangent[0]])
    if np.dot(normal, -center) > 0:
        normal = -normal  # point from the field center into the goal
    return center, tangent, normal, width


def depth_and_along(point, goal):
    """How far a point is past the goal line, and how far it is from the goal's center along the line."""
    center, tangent, normal, _ = mouth(goal)
    offset = np.asarray(point, float) - center
    return float(offset @ normal), float(offset @ tangent)


def finished(ball, goal):
    """Return True if the ball center is FINISH_DEPTH past the line, between the posts."""
    depth, along = depth_and_along(ball, goal)
    return depth >= FINISH_DEPTH and abs(along) <= mouth(goal)[3] / 2


def aim_point(ball, goal):
    """The point the ball would ideally end at: FINISH_DEPTH plus 2 cm past the line, level with the ball but kept inside the posts."""
    center, tangent, normal, width = mouth(goal)
    _, along = depth_and_along(ball, goal)
    along = float(np.clip(along, -width / 2 + POST_INSET, width / 2 - POST_INSET))
    return center + tangent * along + normal * (FINISH_DEPTH + 0.02)


def finish_poses(robot, ball, goal, dt=WAYPOINT_DT):
    """Return eight poses that finish the goal, or None if no slow arc is predicted to.

    Each candidate drives at FINISH_SPEED along one constant arc, with the ball pushed as push_model pushes it: straight away from the robot's center, falling off past SLIP_BEARING.
    Pushing a ball that rides off to one side moves it sideways and further off, so candidates may first turn in place for up to three waypoints to bring the ball onto the robot's nose. The robot stops where the ball reaches STOP_DEPTH,
    with the last step cut short, and the remaining waypoints repeat that pose. Of the arcs that leave the ball finished, the one ending it closest to the aim point wins.
    """
    ball = np.asarray(ball, float)
    depth, along = depth_and_along(ball, goal)
    if not (-FINISH_RANGE <= depth < FINISH_DEPTH) or abs(along) > mouth(goal)[3] / 2:
        return None  # too far from the mouth, outside the posts, or already finished
    offset = ball - (robot.x, robot.y)
    if np.linalg.norm(offset) > CONTACT + 0.04 or abs(wrap(math.atan2(offset[1], offset[0]) - robot.theta)) > SLIP_BEARING:
        return None  # the ball is not against the robot's front
    bearing = wrap(math.atan2(offset[1], offset[0]) - robot.theta)
    best, best_cost = None, math.inf
    # turning first only helps a ball that rides off the nose, so a centered ball tries the arcs alone
    for turns, w in [(k, float(w)) for k in (range(4) if abs(bearing) > TURN_FIRST else [0]) for w in np.linspace(-MAX_TURN_RATE, MAX_TURN_RATE, 9)]:
        poses, end = _arc(robot, ball, goal, w, dt, turns, bearing / (turns * dt) if turns else 0.0)
        if end is None or not finished(end, goal):
            continue
        cost = float(np.linalg.norm(end - aim_point(end, goal)))
        if cost < best_cost:
            best, best_cost = poses, cost
    return best


def _toward(robot, ball):
    offset = np.asarray(ball, float) - (robot.x, robot.y)
    return offset / max(float(np.linalg.norm(offset)), 1e-9)


def _arc(robot, ball, goal, w, dt, turns=0, turn_rate=0.0):
    """Turn in place at turn_rate for `turns` waypoints, then drive one arc, pushing the ball, until it reaches STOP_DEPTH.

    Returns the poses and the ball's end, or None for the ball if it never reached STOP_DEPTH, for example because it slid off.
    """
    pose, poses, stopped = robot, [], False
    # nudge the ball onto the contact circle so a ball estimated a hair short of it still counts as touching
    ball = np.array([robot.x, robot.y]) + _toward(robot, ball) * (CONTACT - 1e-3)
    for k in range(8):
        v, rate = (0.0, turn_rate) if k < turns else (FINISH_SPEED, w)
        for _ in range(SUBSTEPS if not stopped else 0):
            nxt = integrate(pose, v, rate, dt / SUBSTEPS)
            off = ball - (nxt.x, nxt.y)
            if abs(wrap(math.atan2(off[1], off[0]) - nxt.theta)) > PUSH_BEARING:
                pushed = ball  # too far off the nose to push; the robot slides past it
            else:
                pushed, _ = push(nxt, ball)  # a ball the robot is not pressing (turning in place) stays put
            before, after = depth_and_along(ball, goal)[0], depth_and_along(pushed, goal)[0]
            if after >= STOP_DEPTH:
                # cut this substep short so the ball stops at STOP_DEPTH instead of running into the net
                fraction = (STOP_DEPTH - before) / max(after - before, 1e-9)
                pose = integrate(pose, v * fraction, rate * fraction, dt / SUBSTEPS)
                ball, stopped = ball + (pushed - ball) * fraction, True
                break
            pose, ball = nxt, pushed
        poses.append((pose.x, pose.y, pose.theta))
    return np.array(poses), (ball if stopped else None)


def should_finish(robot, ball, goal):
    """Return True if the ball is near the mouth, not yet FINISH_DEPTH in, and a slow arc is predicted to finish it."""
    return finish_poses(robot, ball, goal) is not None


def hold_poses(robot):
    """Eight poses that keep the robot where it is."""
    return np.array([(robot.x, robot.y, robot.theta)] * 8)
