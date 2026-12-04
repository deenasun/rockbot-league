"""Estimate where the robot and ball are between camera frames.

Each camera observation resets the robot's position and heading. Between observations, the estimator moves the robot forward using wheel odometry speeds and the IMU's turning rate. Predictions are only allowed for a limited time after the last observation.

Publishing a prediction does not count as a new observation: the age of each source still tells you how long ago the camera, odometry or IMU last reported.
"""

import itertools
import math

import numpy as np

from .control import fresh
from .geometry import integrate
from .types import Pose2D, State


class Estimator:
    def __init__(self, limits, frame="field"):
        self.limits, self.frame = limits, frame
        self.reset()

    def reset(self):
        self.robot = self.ball = self.goal = self.defender = None
        self.robot_stamp = self.ball_stamp = -1.0
        self.ball_velocity = np.zeros(2)
        self.motion = {"odom": [], "imu": []}
        self.bad = set()

    def _support(self, name, stamp, values):
        history = self.motion[name]
        if not all(math.isfinite(x) for x in (stamp, *values)) or (
            history and stamp <= history[-1][0]
        ):
            self.bad.add(name)
            return False
        history.append((stamp, values))
        self.motion[name] = [row for row in history if row[0] >= stamp - 2]
        self.bad.discard(name)
        return True

    def update_odometry(self, stamp, linear, angular):
        return self._support("odom", stamp, (linear, angular))

    def update_imu(self, stamp, angular):
        return self._support("imu", stamp, (angular,))

    def observe(self, stamp, *, robot=None, ball=None, goal=None, defender=None):
        if not math.isfinite(stamp):
            raise ValueError("nonfinite observation time")
        if robot is not None and stamp > self.robot_stamp:
            if not all(math.isfinite(x) for x in (robot.x, robot.y, robot.theta)):
                raise ValueError("nonfinite robot observation")
            self.robot, self.robot_stamp = robot, stamp
        if ball is not None and stamp > self.ball_stamp:
            point = np.asarray(ball, float)
            if point.shape != (2,) or not np.isfinite(point).all():
                raise ValueError("invalid ball observation")
            dt = stamp - self.ball_stamp
            if self.ball is not None and dt <= self.limits.ball_prediction_timeout:
                self.ball_velocity = 0.5 * self.ball_velocity + 0.5 * (point - self.ball) / dt
            else:
                self.ball_velocity = np.zeros(2)
            self.ball, self.ball_stamp = point, stamp
        if goal is not None:
            self.goal = tuple(map(tuple, goal))
        self.defender = None if defender is None else tuple(defender)

    def _velocity(self, now):
        odom = [row for row in self.motion["odom"] if row[0] <= now + 1e-9]
        if (
            not odom
            or "odom" in self.bad
            or not fresh(odom[-1][0], now, self.limits.sensor_timeout)
        ):
            return None
        v, w = odom[-1][1]
        imu = [row for row in self.motion["imu"] if row[0] <= now + 1e-9]
        if imu and "imu" not in self.bad and fresh(imu[-1][0], now, self.limits.sensor_timeout):
            w = imu[-1][1][0]
        return v, w

    def predict(self, stamp):
        reason = ""
        robot = self.robot or Pose2D(0, 0, 0)
        velocity = self._velocity(stamp)
        if self.robot is None or self.ball is None or self.goal is None:
            reason = "waiting for robot, ball and observed goal"
        elif not fresh(self.robot_stamp, stamp, self.limits.robot_prediction_timeout):
            reason = "stale or future robot observation"
        elif not fresh(self.ball_stamp, stamp, self.limits.ball_prediction_timeout):
            reason = "stale or future ball observation"
        elif stamp > self.robot_stamp + 1e-6:
            if velocity is None:
                reason = "missing or stale odometry support"
            else:
                boundaries = sorted(
                    {
                        self.robot_stamp,
                        stamp,
                        *(
                            row[0]
                            for history in self.motion.values()
                            for row in history
                            if self.robot_stamp < row[0] < stamp
                        ),
                    }
                )
                for a, b in itertools.pairwise(boundaries):
                    twist = self._velocity(a)
                    if twist is None:
                        reason = "gap in odometry support"
                        break
                    robot = integrate(robot, *twist, b - a)
        ball = (
            np.zeros(2)
            if self.ball is None
            else self.ball + self.ball_velocity * max(0, stamp - self.ball_stamp)
        )
        return State(
            stamp,
            robot,
            tuple(ball),
            tuple(self.ball_velocity),
            self.goal or ((0, 0), (0, 0)),
            valid=not reason,
            reason=reason,
            frame=self.frame,
            robot_observed_pose=self.robot,
            robot_velocity=velocity or (0, 0),
            defender=self.defender,
            robot_observed_stamp=self.robot_stamp,
            ball_observed_stamp=self.ball_stamp,
        )
