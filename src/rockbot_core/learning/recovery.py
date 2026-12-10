"""Back away when the robot presses a ball against a goal post and neither moves.

The first version fired on any still ball against the robot's front, and on Lemon (Dec 6, IMG_1023) it backed away from a ball in the middle of the field every time the robot paused to line up behind it. So it now needs the ball beside a post and the robot itself not moving.

From a pinned spot no plan moves the ball, so the robot would press into the post for as long as it runs. Backing up gives the planner a fresh approach from where it can line the ball up with the mouth.
"""

import math

import numpy as np

from ..field import BALL_RADIUS, ROBOT_RADIUS, WAYPOINT_DT
from ..geometry import wrap
from ..types import Pose2D

CONTACT = ROBOT_RADIUS + BALL_RADIUS
STUCK_SECONDS = 3.0  # how long the ball must stay put against the robot's front before backing off
STUCK_DISTANCE = 0.02  # the ball moving less than this in STUCK_SECONDS counts as staying put
BACK_SPEED = 0.1  # m/s while backing off
BACK_SECONDS = 2.0  # backing off for this long moves the robot about 20 cm
NEAR_POST = 0.15  # only a ball this close to a goal post can be pinned; anywhere else a still ball means the robot is lining up
ROBOT_STILL = 0.03  # the robot moving less than this in STUCK_SECONDS means it is pressing, not manoeuvring


def touching(robot, ball):
    """Return True if the ball is against the robot's front."""
    dx, dy = ball[0] - robot.x, ball[1] - robot.y
    bearing = wrap(math.atan2(dy, dx) - robot.theta)
    return math.hypot(dx, dy) <= CONTACT + 0.04 and abs(bearing) <= math.radians(60)


def near_post(ball, goal):
    return min(np.linalg.norm(np.asarray(ball, float) - post) for post in np.asarray(goal, float)) <= NEAR_POST


def in_goal(ball, goal):
    """Return True if the ball is past the goal line between the posts, which is a goal, not a pinned ball."""
    posts = np.asarray(goal, float)
    center = posts.mean(axis=0)
    tangent = posts[1] - posts[0]
    width = float(np.linalg.norm(tangent))
    tangent /= width
    normal = np.array([tangent[1], -tangent[0]])
    if np.dot(normal, -center) > 0:
        normal = -normal  # point from the field center into the goal
    offset = np.asarray(ball, float) - center
    return np.dot(offset, normal) > 0 and abs(np.dot(offset, tangent)) <= width / 2


def back_off_poses(robot, dt=WAYPOINT_DT):
    """Eight poses straight back from the robot at BACK_SPEED, keeping its heading."""
    c, s = math.cos(robot.theta), math.sin(robot.theta)
    return np.array(
        [[robot.x - c * BACK_SPEED * dt * k, robot.y - s * BACK_SPEED * dt * k, robot.theta] for k in range(1, 9)]
    )


def clear_poses(robot, ball, dt=WAYPOINT_DT):
    """Eight poses that take the robot straight away from a ball beside it, keeping its heading: back up if the ball is ahead of the axle, drive forward if it is behind.

    Used when every sampled plan would slap the ball with the side of the guide (Dec 9): chasing a ball beside the robot knocked it further away each time.
    """
    bearing = wrap(math.atan2(ball[1] - robot.y, ball[0] - robot.x) - robot.theta)
    direction = -1.0 if abs(bearing) <= math.pi / 2 else 1.0
    c, s = math.cos(robot.theta), math.sin(robot.theta)
    step = direction * BACK_SPEED * dt
    return np.array([[robot.x + c * step * k, robot.y + s * step * k, robot.theta] for k in range(1, 9)])


class StuckRecovery:
    def __init__(self):
        self.reset()

    def reset(self):
        self.history = []  # (stamp, ball, robot position) while the ball is pinned-looking: against the robot's front, beside a post
        self.backing_until = -math.inf

    def backing(self, stamp):
        return stamp < self.backing_until

    def update(self, state):
        """Record this state and return True if the robot should back off now."""
        stamp = state.stamp
        if self.backing(stamp):
            return True
        ball = np.asarray(state.ball, float)
        robot = np.array([state.robot.x, state.robot.y])
        if not touching(state.robot, ball) or not near_post(ball, state.goal) or in_goal(ball, state.goal):
            self.history = []
            return False
        self.history = [h for h in self.history if h[0] >= stamp - STUCK_SECONDS - 1.0] + [(stamp, ball, robot)]
        oldest_stamp, oldest_ball, oldest_robot = self.history[0]
        if stamp - oldest_stamp < STUCK_SECONDS:
            return False
        ball_moved = max(np.linalg.norm(b - oldest_ball) for _, b, _ in self.history)
        robot_moved = max(np.linalg.norm(r - oldest_robot) for _, _, r in self.history)
        if ball_moved >= STUCK_DISTANCE or robot_moved >= ROBOT_STILL:
            # something moved: keep only the last STUCK_SECONDS so an old push does not hide a new pin
            self.history = [h for h in self.history if h[0] >= stamp - STUCK_SECONDS]
            return False
        self.history = []
        self.backing_until = stamp + BACK_SECONDS
        return True
