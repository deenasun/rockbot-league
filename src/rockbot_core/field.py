"""Field and robot measurements shared by all the code. Units are meters. The origin is the center of the field, +x points toward the goal and +y points left."""

import math
from dataclasses import dataclass, replace

import numpy as np

FIELD_LENGTH = 2.0
FIELD_WIDTH = 1.5
WALL_HEIGHT = 0.10
GOAL_WIDTH = 0.40
GOAL_DEPTH = 0.15
GOAL_CENTER = np.array([FIELD_LENGTH / 2, 0.0])
BALL_RADIUS = 0.05

WHEEL_RADIUS = 0.033
WHEEL_SEPARATION = 0.160
MAX_LINEAR = 0.22
MAX_ANGULAR = 2.84
ROBOT_RADIUS = 0.105  # Planning circle around the wheel axle. A ball touching the robot is ROBOT_RADIUS + BALL_RADIUS ahead.
SAFETY_RADIUS = 0.13  # Circle around the axle containing the whole robot and its ball guide.
LIDAR_X = -0.032  # LiDAR center along the robot's x axis from the wheel axle (negative: behind it).
WALL_MARGIN = 0.01

# Where the ArUco markers sit in the simulation. They match the lab: the 5x5 set of the robots'
# "AR #N" plates, corner tags 0 to 3, and robot tags from the lab plates.
TAG_DICTIONARY = "DICT_5X5_50"
CORNER_TAG_IDS = (0, 1, 2, 3)
CORNER_TAG_POSITIONS = np.array([[-0.92, -0.67], [0.92, -0.67], [0.92, 0.67], [-0.92, 0.67]])
CORNER_TAG_SIZE = 0.10
ROBOT_TAG_ID = 6
DEFENDER_TAG_ID = 5
ROBOT_TAG_SIZE = 0.08
ROBOT_TAG_HEIGHT = 0.21

PHYSICS_DT = 0.002
CONTROL_DT = 0.05
PLAN_DT = 0.2
WAYPOINT_DT = 0.25
CHUNK_SIZE = 8
EPISODE_TIME = 60.0
POST_GOAL_TIME = 2.0


def canonical_goal(length=FIELD_LENGTH):
    return ((length / 2, -GOAL_WIDTH / 2), (length / 2, GOAL_WIDTH / 2))


@dataclass
class FieldState:
    time: float
    robot: np.ndarray
    robot_velocity: np.ndarray
    ball: np.ndarray
    ball_velocity: np.ndarray
    defender: np.ndarray | None = None
    goal: np.ndarray | None = None
    robot_observed_pose: object = None
    robot_observed_stamp: float | None = None
    ball_observed_stamp: float | None = None
    valid: bool = True
    reason: str = ""
    frame: str = "field"
    front_stamp: float | None = None  # the front camera's latest frame and the ball it saw, as in `State`
    front_ball: tuple | None = None

    def copy(self):
        return replace(
            self,
            robot=self.robot.copy(),
            robot_velocity=self.robot_velocity.copy(),
            ball=self.ball.copy(),
            ball_velocity=self.ball_velocity.copy(),
            defender=None if self.defender is None else self.defender.copy(),
            goal=None if self.goal is None else np.array(self.goal),
        )


def to_field_state(state):
    """Convert a navigation `State` into the array that the policy and the simulation use."""
    return FieldState(
        time=state.stamp,
        robot=np.array([state.robot.x, state.robot.y, state.robot.theta]),
        robot_velocity=np.array(state.robot_velocity),
        ball=np.array(state.ball),
        ball_velocity=np.array(state.ball_velocity),
        defender=None if state.defender is None else np.array(state.defender),
        goal=np.array(state.goal),
        robot_observed_stamp=state.robot_observed_stamp,
        ball_observed_stamp=state.ball_observed_stamp,
        robot_observed_pose=state.robot_observed_pose,
        valid=state.valid,
        reason=state.reason,
        frame=state.frame,
        front_stamp=state.front_stamp,
        front_ball=state.front_ball,
    )


def from_field_state(state):
    """Convert the policy and simulation array back into a navigation `State`, in meters."""
    from .types import Pose2D, State

    goal = canonical_goal() if state.goal is None else tuple(tuple(post) for post in state.goal)
    return State(
        stamp=state.time,
        robot=Pose2D(*state.robot[:3]),
        ball=tuple(state.ball[:2]),
        ball_velocity=tuple(state.ball_velocity[:2]),
        goal=goal,
        robot_observed_pose=state.robot_observed_pose,
        valid=state.valid,
        reason=state.reason,
        frame=state.frame,
        robot_velocity=tuple(state.robot_velocity[:2]),
        defender=None if state.defender is None else tuple(state.defender[:2]),
        robot_observed_stamp=state.robot_observed_stamp,
        ball_observed_stamp=state.ball_observed_stamp,
        front_stamp=state.front_stamp,
        front_ball=state.front_ball,
    )


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def goal_heading(ball, goal=None):
    """Return the direction from the ball to the goal, using the measured goal posts or the given goal center."""
    center = GOAL_CENTER if goal is None else np.asarray(goal)
    if center.ndim == 2:
        center = center.mean(axis=0)
    direction = center - np.asarray(ball)[:2]
    return np.arctan2(direction[1], direction[0])


def to_ball_goal_frame(poses, ball, goal=None):
    """Move the origin to the ball and turn the axes so +x points at the goal. Distances do not change."""
    poses = np.asarray(poses, dtype=np.float64)
    heading = goal_heading(ball, goal)
    cos, sin = np.cos(heading), np.sin(heading)
    dx = poses[..., 0] - ball[0]
    dy = poses[..., 1] - ball[1]
    out = poses.copy()
    out[..., 0] = cos * dx + sin * dy
    out[..., 1] = -sin * dx + cos * dy
    if poses.shape[-1] > 2:
        out[..., 2] = wrap_angle(poses[..., 2] - heading)
    return out


def from_ball_goal_frame(poses, ball, goal=None):
    poses = np.asarray(poses, dtype=np.float64)
    heading = goal_heading(ball, goal)
    cos, sin = np.cos(heading), np.sin(heading)
    out = poses.copy()
    out[..., 0] = ball[0] + cos * poses[..., 0] - sin * poses[..., 1]
    out[..., 1] = ball[1] + sin * poses[..., 0] + cos * poses[..., 1]
    if poses.shape[-1] > 2:
        out[..., 2] = wrap_angle(poses[..., 2] + heading)
    return out


def goal_geometry(goal):
    """Describe the goal opening: its right post, a unit vector along the goal line, a unit vector pointing out of the field, and its width."""
    posts = np.asarray(goal, dtype=float)
    if posts.shape != (2, 2) or not np.isfinite(posts).all():
        raise ValueError("two finite goal posts required")
    a, b = posts if posts[0, 1] <= posts[1, 1] else posts[::-1]
    dx, dy = b - a
    width = math.hypot(dx, dy)
    if width == 0.0:
        raise ValueError("goal posts must be distinct")
    tangent = np.array([dx, dy]) / width
    normal = np.array([tangent[1], -tangent[0]])
    return a, tangent, normal, width


def goal_scored(ball, goal=None, ball_radius=BALL_RADIUS):
    """Return True when the whole ball is past the goal line and between the posts."""
    a, tangent, normal, width = goal_geometry(canonical_goal() if goal is None else goal)
    offset = np.asarray(ball)[:2] - a
    depth, along = offset @ normal, offset @ tangent
    return bool(depth >= ball_radius - 1e-9 and ball_radius <= along <= width - ball_radius)


def inside_field(
    point, margin=0.0, goal=None, *, length=FIELD_LENGTH, width=FIELD_WIDTH, goal_depth=GOAL_DEPTH, overhang=0.0
):
    """Check that a circle with the given radius stays clear of the walls and the goal posts.

    `overhang` lets the circle reach that far past the side lines and the far end line (a tape field has no walls there); the goal end stays strict.
    """
    x, y = point[:2]
    if (
        not math.isfinite(x)
        or not math.isfinite(y)
        or min(x + length / 2 + overhang, width / 2 + overhang - abs(y)) < margin
    ):
        return False
    try:
        a, tangent, normal, span = goal_geometry(canonical_goal(length) if goal is None else goal)
    except ValueError:
        return False
    offset = np.array([x, y]) - a
    depth, along = offset @ normal, offset @ tangent
    post_clearance = min(along, span - along)
    if depth > 0.0:
        clearance = min(post_clearance, goal_depth - depth)
    elif post_clearance > 0.0:
        clearance = math.hypot(depth, post_clearance)
    else:
        clearance = -depth
    return clearance >= margin
