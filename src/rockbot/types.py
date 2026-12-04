"""ROS-free contracts. Positions are meters, angles radians, times seconds."""

import math
from dataclasses import dataclass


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
            )
        )


@dataclass(frozen=True)
class Trajectory:
    stamp: float
    start: Pose2D
    poses: tuple[Pose2D, ...]
    dt: float = 0.25
    planner: str = "geometric"
    frame: str = "field"


@dataclass(frozen=True)
class Scan:
    stamp: float
    points: tuple[tuple[float, float], ...]  # Hits in base coordinates at scan time.
    valid: bool = True


@dataclass(frozen=True)
class Command:
    linear: float = 0.0
    angular: float = 0.0
    reason: str = ""


@dataclass(frozen=True)
class Limits:
    field_width: float = 2.0
    field_height: float = 2.0
    robot_radius: float = 0.13  # Include the bumper; measure before live use.
    margin: float = 0.03
    max_linear: float = 0.12
    max_angular: float = 1.2
    linear_accel: float = 0.4
    angular_accel: float = 2.5
    state_timeout: float = 0.4
    plan_timeout: float = 0.5
    scan_timeout: float = 0.3
    control_dt: float = 0.05

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in vars(self).values()):
            raise ValueError("limits must be finite and positive")
        if min(self.field_width, self.field_height) <= 2 * (self.robot_radius + self.margin):
            raise ValueError("field is smaller than the robot footprint")

    def contains(self, p: Pose2D):
        r = self.robot_radius + self.margin
        return r <= p.x <= self.field_width - r and r <= p.y <= self.field_height - r
