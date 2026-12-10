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
FRONT_CONE = math.radians(35)  # the V guide's mouth: a ball within this of the nose is met by the inside of the V
SIDE_REACH = 0.19  # robot center to ball center at which the outside of a wing or the body touches the ball beside the robot
SIDE_BEARING = (math.radians(45), math.radians(100))  # clearly outside the V's mouth and not behind the robot
SIDE_HORIZON = 4  # waypoints (1 s) checked: the robot replans long before the rest
SIDE_COST = 0.3  # added to a slapping plan's cost; a soft penalty, so a good push still wins when every plan brushes the ball
CONTINUITY_WEIGHT = 0.3  # cost per meter that a plan strays from the previous one, so the robot does not switch between fast and slow plans every replan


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


def side_contact(start, poses, ball, dt, horizon=SIDE_HORIZON):
    """Return True if, in the plan's first `horizon` waypoints, the robot closes in on the ball well off its nose, where the outside of the V's wing would slap it away.

    Conservative on purpose: only the stretch the robot drives before it replans counts, only contact clearly outside the V's mouth (SIDE_BEARING), and only closing in or pressing.
    A ball caught by the inside of the V rides along with the nose, and a robot beside the ball that moves away from it is fine.
    """
    ball = np.asarray(ball, float)
    previous, before = start, None
    for pose in poses[:horizon]:
        v, w = segment_twist(previous, pose, dt)
        for k in range(1, SUBSTEPS + 1):
            p = integrate(previous, v, w, k * dt / SUBSTEPS)
            offset = ball - (p.x, p.y)
            distance = float(np.linalg.norm(offset))
            bearing = abs(wrap(math.atan2(offset[1], offset[0]) - p.theta))
            beside = SIDE_BEARING[0] < bearing < SIDE_BEARING[1]
            if beside and before is not None and distance < SIDE_REACH and distance < before - 1e-4:
                return True  # closing in on the ball from the side
            if beside and before is not None and distance < CONTACT + 0.01 and distance <= before + 1e-4:
                return True  # pressing on a ball that sits against the side of the V
            if distance < CONTACT and bearing <= FRONT_CONE:
                return False  # the ball is caught in the V and rides with the nose from here on
            before = distance
        previous = pose
    return False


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


def rank(start, candidates, ball, goal, dt, previous=None, side_margin=False):
    """Order candidate plans best first.

    Plans that push the ball come first, by plan_score plus CONTINUITY_WEIGHT times how far they stray from the previous plan, plus SIDE_COST with `side_margin` if they would
    slap the ball with the side of the guide. The others follow, closest to the previous plan first, so the robot does not switch between ways around the ball or between
    fast and slow plans; with `side_margin`, slapping ones go after the rest of these. Without a previous plan they keep their sampled order.
    The first version ranked every slapping plan last and made the robot circle the ball more on Lemon (Dec 9); this one only nudges.
    """
    plans = [[Pose2D(*p) for p in c] for c in candidates]
    scores = [plan_score(start, plan, ball, goal, dt) for plan in plans]
    slaps = [side_contact(start, plan, ball, dt) if side_margin else False for plan in plans]
    stray = [0.0] * len(candidates)
    if previous is not None:
        previous = np.asarray(previous, float)[:, :2]
        # the previous plan is one replan (about one waypoint) old, so compare each candidate against it shifted one waypoint on
        shifted = np.vstack([previous[1:], previous[-1:]])
        stray = [float(np.mean(np.linalg.norm(np.asarray(c)[:, :2] - shifted, axis=1))) for c in candidates]
    touching = sorted((i for i in range(len(candidates)) if scores[i] is not None),
                      key=lambda i: scores[i] + CONTINUITY_WEIGHT * stray[i] + (SIDE_COST if slaps[i] else 0.0))
    rest = [i for i in range(len(candidates)) if scores[i] is None]
    if previous is not None:
        rest.sort(key=lambda i: stray[i])
    rest.sort(key=lambda i: slaps[i])  # stable: keeps the closeness order within each group
    return touching + rest
