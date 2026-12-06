"""Estimate where the robot and ball are between camera frames.

Each camera observation resets the robot's position and heading. Between observations, the estimator moves the robot forward using wheel odometry speeds and the IMU's turning rate. Predictions are only allowed for a limited time after the last observation.

Publishing a prediction does not count as a new observation: the age of each source still tells you how long ago the camera, odometry or IMU last reported.
"""

import itertools
import math

import numpy as np

from .control import fresh
from .field import BALL_RADIUS, ROBOT_RADIUS
from .geometry import integrate
from .types import Pose2D, State

# A ball last seen this close to the robot, and not behind it, is in its guide: the overhead camera loses it behind the robot while pushing, and the last sliver it sees sits against the robot's side. So the hidden ball is carried along dead ahead, touching the front, instead of left where it was last seen. Dead ahead, not at the angle it was last seen: a ball carried at a fixed angle turns with the robot, so the robot turns toward it forever (Dec 6 lab video).
GUIDE_REACH = ROBOT_RADIUS + BALL_RADIUS + 0.08  # farthest last sighting, from the axle, that counts as in the guide
GUIDE_BEHIND = 0.03  # how far behind the axle a last sighting may be
CARRY_AFTER = 0.2  # seconds unseen before the ball is assumed to ride in the guide
EXTRAPOLATE_FOR = 0.4  # most seconds a free ball keeps moving at its last velocity
LOST_AFTER = 3  # camera frames in a row with the guide in plain view and no ball before the carried ball counts as lost
ROBOT_SHADOW_RADIUS = 0.12  # the robot as a cylinder this wide, for working out what it hides from the camera


def hidden_by_robot(camera, robot, ball, robot_height, ball_radius=BALL_RADIUS):
    """Return True if the robot could hide any of the ball from the overhead camera.

    The robot is a cylinder of ROBOT_SHADOW_RADIUS up to robot_height. The ball counts as hidden if the line from the camera to its center or to its top passes through that cylinder.
    """
    camera = np.asarray(camera, float)
    center = np.array([robot.x, robot.y])
    for height in (ball_radius, 2 * ball_radius):
        target = np.array([ball[0], ball[1], height])
        for t in np.linspace(0, 1, 60):
            point = camera + t * (target - camera)
            if point[2] <= robot_height and np.linalg.norm(point[:2] - center) <= ROBOT_SHADOW_RADIUS:
                return True
    return False


class Estimator:
    def __init__(self, limits, frame="field"):
        self.limits, self.frame = limits, frame
        self.reset()

    def reset(self):
        self.robot = self.ball = self.goal = self.defender = None
        self.robot_stamp = self.ball_stamp = -1.0
        self.ball_velocity = np.zeros(2)
        self.guide_offset = None
        self.misses = 0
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
            self.guide_offset = None
            self.misses = 0
            if self.robot is not None:
                r = robot if robot is not None else self.robot
                dx, dy = point[0] - r.x, point[1] - r.y
                c, s = math.cos(r.theta), math.sin(r.theta)
                forward, sideways = c * dx + s * dy, -s * dx + c * dy
                if math.hypot(forward, sideways) <= GUIDE_REACH and forward >= -GUIDE_BEHIND:
                    self.guide_offset = (ROBOT_RADIUS + BALL_RADIUS, 0.0)
        if goal is not None:
            self.goal = tuple(map(tuple, goal))
        self.defender = None if defender is None else tuple(defender)

    def ball_missing(self, stamp, camera, robot_height):
        """Call when a camera frame shows no ball. A carried ball that the robot could not be hiding has fallen out of the guide.

        Without this the robot drives on for the whole ball timeout as if it still had the ball, then sees it again far behind.
        """
        if self.guide_offset is None or self.robot is None or stamp - self.ball_stamp <= CARRY_AFTER:
            return
        state = self.predict(stamp)
        if hidden_by_robot(camera, state.robot, state.ball, robot_height):
            self.misses = 0
            return
        self.misses += 1
        if self.misses >= LOST_AFTER:
            self.guide_offset = None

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
        unseen = max(0.0, stamp - self.ball_stamp)
        ball_velocity = self.ball_velocity
        if self.ball is None:
            ball = np.zeros(2)
        elif self.guide_offset is not None and unseen > CARRY_AFTER:
            forward, sideways = self.guide_offset
            c, s = math.cos(robot.theta), math.sin(robot.theta)
            ball = np.array([robot.x + c * forward - s * sideways, robot.y + s * forward + c * sideways])
            ball_velocity = np.array([c, s]) * (velocity or (0, 0))[0]
        else:
            ball = self.ball + self.ball_velocity * min(unseen, EXTRAPOLATE_FOR)
        return State(
            stamp,
            robot,
            tuple(ball),
            tuple(ball_velocity),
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
