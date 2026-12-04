"""Field geometry, robot limits, rates and frames shared by the sim, the planners, training and the ROS nodes.

Field frame: origin at the center of the field, x toward the goal, y to the left, z up, meters and radians.
"""

from dataclasses import dataclass

import numpy as np

FIELD_LENGTH = 2.0
FIELD_WIDTH = 1.5
WALL_HEIGHT = 0.10
GOAL_WIDTH = 0.40
GOAL_DEPTH = 0.15
GOAL_CENTER = np.array([FIELD_LENGTH / 2, 0.0])

BALL_RADIUS = 0.05

# turtlebot3 burger
WHEEL_RADIUS = 0.033
WHEEL_SEPARATION = 0.160
MAX_LINEAR = 0.22
MAX_ANGULAR = 2.84
ROBOT_RADIUS = 0.105

# aruco tags from DICT_4X4_50: four on the floor at the field corners, one on a plate above each robot's lidar
TAG_DICTIONARY = "DICT_4X4_50"
CORNER_TAG_IDS = (0, 1, 2, 3)
CORNER_TAG_POSITIONS = np.array([[-0.92, -0.67], [0.92, -0.67], [0.92, 0.67], [-0.92, 0.67]])
CORNER_TAG_SIZE = 0.10
ROBOT_TAG_ID = 10
DEFENDER_TAG_ID = 11
ROBOT_TAG_SIZE = 0.08
ROBOT_TAG_HEIGHT = 0.21

PHYSICS_DT = 0.002
CONTROL_DT = 0.05
PLAN_DT = 0.2
WAYPOINT_DT = 0.25
CHUNK_SIZE = 8
EPISODE_TIME = 60.0
POST_GOAL_TIME = 2.0


@dataclass
class FieldState:
    time: float
    robot: np.ndarray
    robot_velocity: np.ndarray
    ball: np.ndarray
    ball_velocity: np.ndarray
    defender: np.ndarray | None = None

    def copy(self):
        return FieldState(
            self.time,
            self.robot.copy(),
            self.robot_velocity.copy(),
            self.ball.copy(),
            self.ball_velocity.copy(),
            None if self.defender is None else self.defender.copy(),
        )


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def goal_heading(ball):
    direction = GOAL_CENTER - np.asarray(ball)[:2]
    return np.arctan2(direction[1], direction[0])


def to_ball_goal_frame(poses, ball):
    """Field-frame poses (..., 2) or (..., 3) into the frame centered on the ball with x toward the goal."""
    poses = np.asarray(poses, dtype=np.float64)
    heading = goal_heading(ball)
    cos, sin = np.cos(heading), np.sin(heading)
    dx = poses[..., 0] - ball[0]
    dy = poses[..., 1] - ball[1]
    out = poses.copy()
    out[..., 0] = cos * dx + sin * dy
    out[..., 1] = -sin * dx + cos * dy
    if poses.shape[-1] > 2:
        out[..., 2] = wrap_angle(poses[..., 2] - heading)
    return out


def from_ball_goal_frame(poses, ball):
    poses = np.asarray(poses, dtype=np.float64)
    heading = goal_heading(ball)
    cos, sin = np.cos(heading), np.sin(heading)
    out = poses.copy()
    out[..., 0] = ball[0] + cos * poses[..., 0] - sin * poses[..., 1]
    out[..., 1] = ball[1] + sin * poses[..., 0] + cos * poses[..., 1]
    if poses.shape[-1] > 2:
        out[..., 2] = wrap_angle(poses[..., 2] + heading)
    return out


def goal_scored(ball):
    return ball[0] > FIELD_LENGTH / 2 and abs(ball[1]) < GOAL_WIDTH / 2


def inside_field(point, margin=0.0):
    return (abs(point[0]) <= FIELD_LENGTH / 2 - margin) and (abs(point[1]) <= FIELD_WIDTH / 2 - margin)
