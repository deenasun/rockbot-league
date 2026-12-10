"""Dribble: once the ball sits in the V, carry it toward the goal along gentle arcs, instead of leaving it to the flow model.

On Lemon (Dec 9, IMG_1118) the robot had the ball in the V within 30 s, then carried it toward a side line, lost it, and circled it for another two minutes before scoring.
The flow model gets the ball into the V well enough; what it does with a held ball is the slow part. A held ball rides at the nose (the V guide), so where it goes is known:
of a few constant arcs, gentle enough that the V keeps the ball, the one that ends the ball closest to the goal while keeping it inside the lines wins.
If none makes progress, or the ball is not in the V, the flow model plans as before; near the mouth the finish push takes over.
"""

import math

import numpy as np

from ..field import BALL_RADIUS, FIELD_LENGTH, FIELD_WIDTH, WAYPOINT_DT
from ..geometry import integrate, wrap
from .finish import depth_and_along, mouth
from .push_model import CONTACT, SUBSTEPS

DRIBBLE_SPEED = 0.15  # m/s, the governor's carry speed
DRIBBLE_TURN_RATE = 0.6  # rad/s, the sharpest arc that keeps the ball in the V
HELD_BEARING = math.radians(20)  # only a ball this close to the nose is dribbled; one nearer the V's edge slid out in the sim when the robot turned
AWAY_TURN_RATE = 0.2  # rad/s, the most the robot turns away from the side the ball rides on
MIN_PROGRESS = 0.03  # meters the ball must get closer to the goal over the plan, or the flow model plans instead
EDGE = BALL_RADIUS + 0.03  # the carried ball keeps at least this much room from the side and far lines


def bearing_of(robot, ball):
    offset = np.asarray(ball, float) - (robot.x, robot.y)
    return float(np.linalg.norm(offset)), wrap(math.atan2(offset[1], offset[0]) - robot.theta)


def held(robot, ball):
    """Return True if the ball sits well inside the V: against the robot's front, within HELD_BEARING of the nose."""
    distance, bearing = bearing_of(robot, ball)
    return distance <= CONTACT + 0.04 and abs(bearing) <= HELD_BEARING


def dribble_poses(robot, ball, goal, dt=WAYPOINT_DT):
    """Eight poses that carry a held ball toward the goal, or None if the ball is not held or no gentle arc brings it closer while keeping it in."""
    if not held(robot, ball):
        return None
    center, _, normal, _ = mouth(goal)
    aim = center + normal * 0.1
    start = float(np.linalg.norm(np.asarray(ball, float) - aim))
    best, best_distance = None, start - MIN_PROGRESS
    _, bearing = bearing_of(robot, ball)
    for w in np.linspace(-DRIBBLE_TURN_RATE, DRIBBLE_TURN_RATE, 13):
        if w * bearing < 0 and abs(w) > AWAY_TURN_RATE:
            continue  # turning hard away from the ball's side swings the V out from under it
        poses, end = _carry_arc(robot, goal, float(w), dt)
        if end is None:
            continue
        distance = float(np.linalg.norm(end - aim))
        if distance < best_distance:
            best, best_distance = poses, distance
    return best


def _carry_arc(robot, goal, w, dt):
    """Drive one arc with the ball riding at the nose. Returns the poses and the ball's end, or None for the ball if it would leave the field outside the goal mouth."""
    lane = mouth(goal)[3] / 2 - BALL_RADIUS
    pose, poses, ball = robot, [], None
    for _ in range(8):
        for _ in range(SUBSTEPS):
            pose = integrate(pose, DRIBBLE_SPEED, w, dt / SUBSTEPS)
            c, s = math.cos(pose.theta), math.sin(pose.theta)
            ball = np.array([pose.x + c * CONTACT, pose.y + s * CONTACT])
            depth, along = depth_and_along(ball, goal)
            if depth > -BALL_RADIUS and abs(along) > lane:
                return poses, None  # into a post or along the goal line outside the mouth
            if abs(ball[1]) > FIELD_WIDTH / 2 - EDGE or ball[0] < -FIELD_LENGTH / 2 + EDGE:
                return poses, None  # toward a side or far line: an out-of-bounds ball is lost
        poses.append((pose.x, pose.y, pose.theta))
    return np.array(poses), ball
