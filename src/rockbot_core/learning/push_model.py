"""Predict where a plan would send the ball, so the planner can choose among several flow samples.

The model is deliberately pessimistic about the guide: a ball touching the robot's front is pushed straight away from the robot's center,
so a ball riding off-center keeps drifting sideways and falls off past SLIP_BEARING, as it did with the paper guide in the lab.
A good guide only makes the real ball behave better than predicted.
"""

import math

import numpy as np

from ..field import BALL_RADIUS, ROBOT_RADIUS
from ..geometry import integrate, wrap
from ..types import Pose2D

CONTACT = ROBOT_RADIUS + BALL_RADIUS
SLIP_BEARING = math.radians(60)  # a ball this far off the robot's heading slides off its front
SUBSTEPS = 5  # pushes worked out between two waypoints
POST_CLEARANCE = BALL_RADIUS + 0.02  # a ball center closer than this to a goal post is pressed against it and stops
PINNED_COST = 0.3  # extra cost for a plan that ends with the ball pressed against a post


def segment_twist(a, b, dt):
    """Forward speed and turn rate that drive from pose a to pose b in dt along an arc."""
    turn = wrap(b.theta - a.theta)
    mid = a.theta + turn / 2
    chord = (b.x - a.x) * math.cos(mid) + (b.y - a.y) * math.sin(mid)
    sinc = 1.0 if abs(turn) < 1e-9 else math.sin(turn / 2) / (turn / 2)
    return chord / (sinc * dt), turn / dt


def push(robot, ball):
    """Return the ball after the robot at this pose has pushed it, and whether it is still on the robot's front."""
    offset = np.asarray(ball, float) - (robot.x, robot.y)
    distance = float(np.linalg.norm(offset))
    bearing = wrap(math.atan2(offset[1], offset[0]) - robot.theta)
    if distance >= CONTACT or abs(bearing) > SLIP_BEARING or distance < 1e-9:
        return np.asarray(ball, float), False
    return np.array([robot.x, robot.y]) + offset / distance * CONTACT, True


def predict_ball(start, poses, ball, dt, posts=()):
    """Follow the plan from pose `start` and push the ball along the way. A push that would drive the ball into one of `posts` leaves it where it is.

    Returns the ball's end position, the direction of its last push (None if never pushed), whether the ball is still on the robot's front at the end, and whether a post stopped it.
    """
    ball = np.asarray(ball, float)
    posts = np.asarray(posts, float).reshape(-1, 2)
    direction, pushing = None, False
    previous = start
    for pose in poses:
        v, w = segment_twist(previous, pose, dt)
        for k in range(1, SUBSTEPS + 1):
            before = ball
            pushed, pushing = push(integrate(previous, v, w, k * dt / SUBSTEPS), ball)
            if len(posts) and np.min(np.linalg.norm(posts - pushed, axis=1)) < POST_CLEARANCE:
                # the post holds the ball and the ball holds the robot, so nothing moves from here on
                return ball, direction if direction is not None else np.zeros(2), True, True
            ball = pushed
            moved = ball - before
            if pushing and np.linalg.norm(moved) > 1e-6:
                direction = moved / np.linalg.norm(moved)
        previous = pose
    return ball, direction, pushing, False


def plan_score(start, poses, ball, goal, dt):
    """Lower is better: how far the predicted ball ends from a point 10 cm inside the goal mouth.

    A ball sent across the goal line outside the posts costs 10, and one left pressed against a post costs PINNED_COST more. Returns None when the plan never pushes the ball, because then the push model has nothing to say.
    Scoring the ball's end point beat scoring where its last push would cross the goal line (23 against 15 to 17 goals of 45 in a toy world with a guide that lets the ball slip), because moving the ball forward matters more than aiming it exactly.
    """
    posts = np.asarray(goal, float)
    center = posts.mean(axis=0)
    tangent = posts[1] - posts[0]
    width = float(np.linalg.norm(tangent))
    tangent /= width
    normal = np.array([tangent[1], -tangent[0]])
    if np.dot(normal, center - np.asarray(ball)) < 0:
        normal = -normal  # point from the field into the goal
    end, direction, _, pinned = predict_ball(start, poses, ball, dt, posts)
    if direction is None:
        return None
    if np.dot(end - center, normal) > 0 and abs(np.dot(end - center, tangent)) > width / 2 - BALL_RADIUS:
        return 10.0
    return float(np.linalg.norm(end - (center + normal * 0.1))) + (PINNED_COST if pinned else 0.0)


def rank(start, candidates, ball, goal, dt, previous=None):
    """Order candidate plans best first.

    Plans that push the ball come first, by plan_score. The rest follow, closest to the previous plan first, so the robot does not switch between ways around the ball; without a previous plan they keep their sampled order.
    """
    scores = [plan_score(start, [Pose2D(*p) for p in c], ball, goal, dt) for c in candidates]
    touching = sorted((i for i, s in enumerate(scores) if s is not None), key=lambda i: scores[i])
    rest = [i for i, s in enumerate(scores) if s is None]
    if previous is not None:
        previous = np.asarray(previous, float)[:, :2]
        rest.sort(key=lambda i: np.linalg.norm(np.asarray(candidates[i])[:, :2] - previous))
    return touching + rest
