"""The model's inputs and outputs, written in the ball-goal frame: the origin is at the ball, +x points at the goal center and +y points left.

state_to_features returns the input vector, whose entries are named in STATE_NAMES. An action is a (CHUNK_SIZE, 4) array of waypoints, each stored as x, y, cos(heading), sin(heading) in that frame.

Mirroring flips the field across its center line, so y becomes -y. The ball-goal frame flips along with it, which means that in features and actions, mirroring flips the sign of every y and sin entry.
"""

import numpy as np

from rockbot_core.field import (
    GOAL_CENTER,
    FieldState,
    from_ball_goal_frame,
    goal_heading,
    to_ball_goal_frame,
)
from rockbot_core.types import Pose2D, State

STATE_NAMES = [
    "robot_x",
    "robot_y",
    "robot_cos",
    "robot_sin",
    "ball_velocity_x",
    "ball_velocity_y",
    "goal_distance",
    "defender_x",
    "defender_y",
    "defender_present",
    "ball_field_x",
    "ball_field_y",
]
ACTION_NAMES = ["x", "y", "cos", "sin"]
STATE_DIM = len(STATE_NAMES)
ACTION_DIM = len(ACTION_NAMES)

FLIPPED_BY_MIRROR = ["robot_y", "robot_sin", "ball_velocity_y", "defender_y", "ball_field_y"]
STATE_MIRROR_SIGNS = np.array(
    [-1.0 if name in FLIPPED_BY_MIRROR else 1.0 for name in STATE_NAMES], dtype=np.float32
)
ACTION_MIRROR_SIGNS = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32)


def has_defender(defender):
    return defender is not None and not np.isnan(defender).any()


def state_to_features(state: State | FieldState) -> np.ndarray:
    ball = np.asarray(state.ball, dtype=np.float64)[:2]
    robot_pose = state.robot
    if isinstance(robot_pose, Pose2D):
        robot_pose = [robot_pose.x, robot_pose.y, robot_pose.theta]
    robot = to_ball_goal_frame(robot_pose, ball, state.goal)

    heading = goal_heading(ball, state.goal)
    cos, sin = np.cos(heading), np.sin(heading)
    velocity = np.asarray(state.ball_velocity, dtype=np.float64)
    velocity_x = cos * velocity[0] + sin * velocity[1]
    velocity_y = -sin * velocity[0] + cos * velocity[1]

    goal_distance = np.linalg.norm(
        (GOAL_CENTER if state.goal is None else np.mean(state.goal, axis=0)) - ball
    )

    if has_defender(state.defender):
        defender_x, defender_y = to_ball_goal_frame(
            np.asarray(state.defender)[:2], ball, state.goal
        )
        defender = [defender_x, defender_y, 1.0]
    else:
        defender = [0.0, 0.0, 0.0]

    features = [
        robot[0],
        robot[1],
        np.cos(robot[2]),
        np.sin(robot[2]),
        velocity_x,
        velocity_y,
        goal_distance,
    ]
    features += defender
    features += [ball[0], ball[1]]
    return np.array(features, dtype=np.float32)


def waypoints_to_action(waypoints, ball, goal=None) -> np.ndarray:
    """Convert waypoints from field coordinates, shape (..., CHUNK_SIZE, 3), to the ball-goal frame for this ball position, shape (..., CHUNK_SIZE, 4)."""
    poses = to_ball_goal_frame(
        np.asarray(waypoints, dtype=np.float64)[..., :3], np.asarray(ball)[:2], goal
    )
    action = np.stack(
        [poses[..., 0], poses[..., 1], np.cos(poses[..., 2]), np.sin(poses[..., 2])], axis=-1
    )
    return action.astype(np.float32)


def action_to_waypoints(action, ball, goal=None) -> np.ndarray:
    action = np.asarray(action, dtype=np.float64)
    poses = np.stack(
        [action[..., 0], action[..., 1], np.arctan2(action[..., 3], action[..., 2])], axis=-1
    )
    return from_ball_goal_frame(poses, np.asarray(ball)[:2], goal)


def action_to_offsets(action, features):
    """Express waypoint positions as offsets from where the robot is now. The axes stay those of the ball-goal frame.

    A model that predicts offsets cannot be wrong about where the first waypoints start, only about how far they move. That matters because the speed check looks at the first waypoints.
    """
    offsets = np.array(action, dtype=np.float32)
    offsets[..., :2] -= np.asarray(features)[..., None, :2]
    return offsets


def offsets_to_action(offsets, features):
    action = np.array(offsets, dtype=np.float32)
    action[..., :2] += np.asarray(features)[..., None, :2]
    return action


def mirror_poses(poses) -> np.ndarray:
    """Flip points, shape (..., 2), or poses, shape (..., 3), across the line y = 0."""
    mirrored = np.array(poses, dtype=np.float64)
    mirrored[..., 1] *= -1
    if mirrored.shape[-1] > 2:
        mirrored[..., 2] *= -1
    return mirrored


def mirror_state(state: FieldState) -> FieldState:
    mirrored = state.copy()
    mirrored.robot = mirror_poses(state.robot)
    mirrored.robot_velocity = np.array(
        [state.robot_velocity[0], -state.robot_velocity[1]], dtype=np.float64
    )
    mirrored.ball = mirror_poses(state.ball)
    mirrored.ball_velocity = mirror_poses(state.ball_velocity)
    if state.defender is not None:
        mirrored.defender = mirror_poses(state.defender)
    if state.goal is not None:
        mirrored.goal = mirror_poses(state.goal)[::-1]
    return mirrored


def mirror_features(features) -> np.ndarray:
    return (np.asarray(features) * STATE_MIRROR_SIGNS).astype(np.float32)


def mirror_action(action) -> np.ndarray:
    return (np.asarray(action) * ACTION_MIRROR_SIGNS).astype(np.float32)
