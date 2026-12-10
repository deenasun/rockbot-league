"""Plain data types shared by all the code, with no ROS dependency. Positions are in meters, angles in radians and times in seconds."""

import math
from dataclasses import dataclass

import numpy as np

from .field import (
    BALL_RADIUS,
    CONTROL_DT,
    FIELD_LENGTH,
    FIELD_WIDTH,
    GOAL_DEPTH,
    MAX_ANGULAR,
    MAX_LINEAR,
    SAFETY_RADIUS,
    WALL_MARGIN,
    WAYPOINT_DT,
    WHEEL_RADIUS,
    WHEEL_SEPARATION,
    inside_field,
)


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    theta: float


@dataclass(frozen=True)
class State:
    stamp: float
    robot: Pose2D
    ball: tuple[float, float]
    ball_velocity: tuple[float, float]
    goal: tuple[tuple[float, float], tuple[float, float]]
    valid: bool = True
    reason: str = ""
    frame: str = "field"
    robot_observed_pose: Pose2D | None = None
    robot_velocity: tuple[float, float] = (
        0.0,
        0.0,
    )  # Forward speed (m/s) and turning rate (rad/s).
    defender: tuple[float, float] | None = None
    robot_observed_stamp: float | None = None
    ball_observed_stamp: float | None = None
    # The robot's own front camera: the time of its latest frame (None without a front camera), and the ball it saw, (forward, left) in meters from the
    # middle of the axle, or None when its latest frames do not show the ball. The flow planner checks its expectations against these (learning/flow.py).
    front_stamp: float | None = None
    front_ball: tuple[float, float] | None = None

    def __post_init__(self):
        if self.robot_observed_pose is None:
            object.__setattr__(self, "robot_observed_pose", self.robot)
        if self.robot_observed_stamp is None:
            object.__setattr__(self, "robot_observed_stamp", self.stamp)
        if self.ball_observed_stamp is None:
            object.__setattr__(self, "ball_observed_stamp", self.stamp)

    def finite(self):
        return all(
            math.isfinite(v)
            for v in (
                self.stamp,
                self.robot.x,
                self.robot.y,
                self.robot.theta,
                *self.ball,
                *self.ball_velocity,
                *self.goal[0],
                *self.goal[1],
                *self.robot_velocity,
                *(self.defender if self.defender is not None else ()),
                self.robot_observed_stamp,
                self.ball_observed_stamp,
                *(() if self.front_stamp is None else (self.front_stamp,)),
                *(self.front_ball if self.front_ball is not None else ()),
                *(
                    (
                        self.robot_observed_pose.x,
                        self.robot_observed_pose.y,
                        self.robot_observed_pose.theta,
                    )
                    if self.robot_observed_pose is not None
                    else ()
                ),
            )
        )


@dataclass(frozen=True)
class Trajectory:
    stamp: float
    start: Pose2D
    poses: tuple[Pose2D, ...]
    dt: float = WAYPOINT_DT
    planner: str = "geometric"
    frame: str = "field"


@dataclass(frozen=True)
class Scan:
    stamp: float
    points: tuple[
        tuple[float, float], ...
    ]  # Obstacle points relative to the robot, where it was when the scan was taken.
    valid: bool = True


@dataclass(frozen=True)
class Command:
    linear: float = 0.0
    angular: float = 0.0
    reason: str = ""


@dataclass(frozen=True)
class Limits:
    field_width: float = FIELD_LENGTH  # Size along x, toward the goal.
    field_height: float = FIELD_WIDTH  # Size along y.
    robot_radius: float = SAFETY_RADIUS
    margin: float = WALL_MARGIN
    max_linear: float = MAX_LINEAR
    max_angular: float = MAX_ANGULAR
    linear_accel: float = 0.4
    angular_accel: float = 2.5
    state_timeout: float = 0.4
    plan_timeout: float = 0.5
    scan_timeout: float = 0.3
    control_dt: float = CONTROL_DT
    robot_prediction_timeout: float = 0.75
    ball_prediction_timeout: float = 0.4
    sensor_timeout: float = 0.3
    wheel_radius: float = WHEEL_RADIUS
    wheel_separation: float = WHEEL_SEPARATION
    goal_depth: float = GOAL_DEPTH
    ball_radius: float = BALL_RADIUS
    plan_speed_tolerance: float = 0.1  # how far a plan may exceed the speed limits; commands are clipped anyway
    max_lateral_step: float = 0.015  # most a plan may slide sideways between two waypoints, in meters
    overhang: float = 0.0  # how far the robot's outline may reach past the side lines and the far end line; 0 for walls (the sim), 0.10 for the lab's tape. The ball still must stay in.
    wall_scan_margin: float = 0.05  # LiDAR points this close to a field wall, or beyond it, are the wall, not obstacles
    goal_scan_margin: float = 0.08  # LiDAR points this close to the goal frame or behind its line are the goal itself, not obstacles

    def __post_init__(self):
        if any(not math.isfinite(v) or (v <= 0 and k != "overhang") or v < 0 for k, v in vars(self).items()):
            raise ValueError("limits must be finite and positive (overhang may be 0)")
        if min(self.field_width, self.field_height) <= 2 * (self.robot_radius + self.margin):
            raise ValueError("field is smaller than the robot footprint")

    def contains(self, p: Pose2D, goal=None, footprint=True):
        """Return True if the robot stays clear of the walls and posts.

        The robot is a circle of robot_radius plus margin. With footprint=False, only its center point is checked.
        """
        return math.isfinite(p.theta) and inside_field(
            (p.x, p.y),
            self.robot_radius + self.margin if footprint else 0.0,
            goal,
            length=self.field_width,
            width=self.field_height,
            goal_depth=self.goal_depth,
            overhang=self.overhang if footprint else 0.0,  # the center itself stays inside the lines, where the tracker accepts it
        )

    def footprint_depths(self, p: Pose2D, goal=None, defender=None):
        """Return how far the robot's outline reaches into the wall margin and the defender margin, as (wall, defender). See motion.feasibility."""
        from .motion.feasibility import footprint_depths

        return np.array(
            footprint_depths(
                (p.x, p.y, p.theta),
                goal,
                defender,
                self.margin,
                self.field_width,
                self.field_height,
                self.goal_depth,
                self.overhang,
            )
        )
