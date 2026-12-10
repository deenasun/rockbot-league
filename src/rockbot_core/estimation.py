"""Estimate where the robot and ball are between camera frames.

Between observations, the estimator moves the robot forward using wheel odometry speeds and the IMU's turning rate. Each camera observation of the robot is blended with that prediction rather than replacing it:
on Lemon (Dec 9) the robot tag's pose wobbled by a centimeter or two and a few degrees from frame to frame, and steering straight from each raw fix made the robot jitter. A fix far from the prediction is a tag glitch and is dropped,
unless several in a row agree, which means the robot really is somewhere else (picked up and moved, say). Predictions are only allowed for a limited time after the last observation.

Publishing a prediction does not count as a new observation: the age of each source still tells you how long ago the camera, odometry or IMU last reported.

The robot's own front camera, when it runs, measures the ball relative to the nose directly (see front_camera and observe_front). Without it nothing here changes.
"""

import itertools
import math

import numpy as np

from .control import fresh
from .field import BALL_RADIUS, ROBOT_RADIUS
from .geometry import integrate, wrap
from .types import Pose2D, State

# A ball last seen this close to the robot, and not behind it, is in its guide: the overhead camera loses it behind the robot while pushing, and the last sliver it sees sits against the robot's side. So the hidden ball is carried along dead ahead, touching the front, instead of left where it was last seen. Dead ahead, not at the angle it was last seen: a ball carried at a fixed angle turns with the robot, so the robot turns toward it forever (Dec 6 lab video).
GUIDE_REACH = ROBOT_RADIUS + BALL_RADIUS + 0.08  # farthest last sighting, from the axle, that counts as in the guide
GUIDE_BEHIND = 0.03  # how far behind the axle a last sighting may be
CARRY_AFTER = 0.2  # seconds unseen before the ball is assumed to ride in the guide
EXTRAPOLATE_FOR = 0.4  # most seconds a free ball keeps moving at its last velocity
LOST_AFTER = 3  # camera frames in a row with the guide in plain view and no ball before the carried ball counts as lost
POSITION_GAIN = 0.35  # share of each camera fix's position blended into the odometry prediction
HEADING_GAIN = 0.25  # the same for heading, which the tag measures worse and the IMU tracks better
GLITCH_DISTANCE = 0.12  # a fix this far from the prediction is a tag glitch
GLITCH_ANGLE = 0.5  # radians; likewise for heading
RELOCK_AFTER = 3  # glitch-sized fixes in a row, agreeing with each other, mean the robot really moved there
TRACK_SPEED = 0.06  # m/s forward, and
TRACK_TURN = 0.25  # rad/s turning at most, count as driving straight for the heading check
TRACK_SECONDS = 1.0
TRACK_DISTANCE = 0.06  # meters the tag must move before its direction of travel counts
ROBOT_SHADOW_RADIUS = 0.12  # the robot as a cylinder this wide, for working out what it hides from the camera
# Within FRONT_TRUST of the axle a front-camera sighting sets the ball's position. A half-pixel error in the ball's apparent radius is 0.5 d^2 / (f R) of distance:
# 1.5 cm at 0.5 m for a 3.7 cm pickleball at 320x180 and 70 degrees (f = 228 px), 6 cm at 1 m and 13 cm at 1.5 m, while the overhead camera's error relative to the robot
# is the tag's few centimeters of offset plus its heading error times the distance. So close in the front camera is better, and close in is where the robot hides the ball.
FRONT_TRUST = 0.5
FRONT_HOLD = 0.3  # seconds a close front sighting keeps the overhead camera's ball estimate out
FRONT_MISSES = 2  # front frames in a row without the ball before it counts as out of view (15 fps: 0.13 s, under CARRY_AFTER); one blurred frame is not a slip
FRONT_JUMP = 0.15  # meters between consecutive sightings that is a glitch until a second sighting agrees
FRONT_RUNNING = 0.5  # seconds after its last frame that the front camera counts as running
V_MOUTH = math.radians(30)  # a ball farther than this off the nose is outside the V's mouth (the wings splay 35 degrees)


def in_mouth(relative):
    """Return True if a ball at `relative`, (forward, left) from the axle, sits in the V: against the front and within V_MOUTH of the nose."""
    forward, left = relative
    return math.hypot(forward, left) <= ROBOT_RADIUS + BALL_RADIUS + 0.05 and abs(math.atan2(left, forward)) <= V_MOUTH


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
    def __init__(self, limits, frame="field", smooth=True):
        self.limits, self.frame, self.smooth = limits, frame, smooth
        self.reset()

    def reset(self):
        self.robot = self.ball = self.goal = self.defender = None
        self.camera_robot = None  # the last raw camera fix, kept for training data
        self.glitches = []
        self.track = []  # recent raw fixes while driving straight, for heading_error
        self.heading_error = None  # how far the tag's heading is off the direction the robot drives, in radians; None until measured
        self.robot_stamp = self.ball_stamp = -1.0
        self.ball_velocity = np.zeros(2)
        self.guide_offset = None
        self.misses = 0
        self.motion = {"odom": [], "imu": []}
        self.bad = set()
        self.ball_source = "overhead"  # the camera behind the last ball observation; velocity is only differenced within one camera
        self.front_stamp = None  # time of the latest front-camera frame; None while there is no front camera
        self.front_ball = self.front_ball_stamp = None  # the latest front sighting, (forward, left) from the axle, and its time; None once FRONT_MISSES frames lack the ball
        self.front_misses = 0
        self.front_pending = None  # a sighting that jumped from the last one, held until a second agrees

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
            self._observe_robot(stamp, robot)
        if ball is not None and stamp > self.ball_stamp:
            point = np.asarray(ball, float)
            if point.shape != (2,) or not np.isfinite(point).all():
                raise ValueError("invalid ball observation")
            if not self._front_holds(stamp):
                self._observe_ball(stamp, point, robot, "overhead")
        if goal is not None:
            self.goal = tuple(map(tuple, goal))
        self.defender = None if defender is None else tuple(defender)

    def _observe_ball(self, stamp, point, robot, source):
        """Take a ball observation in the field frame from one camera. `robot` is the pose the ball was seen relative to, if there is one."""
        dt = stamp - self.ball_stamp
        if self.ball is not None and dt <= self.limits.ball_prediction_timeout:
            if source == self.ball_source:
                self.ball_velocity = 0.5 * self.ball_velocity + 0.5 * (point - self.ball) / dt
            # a switch between cameras keeps the velocity: the two cameras' offset from each other is not the ball moving
        else:
            self.ball_velocity = np.zeros(2)
        self.ball, self.ball_stamp, self.ball_source = point, stamp, source
        self.guide_offset = None
        self.misses = 0
        if self.robot is not None:
            r = robot if robot is not None else self.robot
            dx, dy = point[0] - r.x, point[1] - r.y
            c, s = math.cos(r.theta), math.sin(r.theta)
            forward, sideways = c * dx + s * dy, -s * dx + c * dy
            if math.hypot(forward, sideways) <= GUIDE_REACH and forward >= -GUIDE_BEHIND:
                if not self._front_running(stamp) or (self.front_ball is not None and in_mouth(self.front_ball)):
                    # the front camera always sees a ball in the V, so while it runs a ball is only carried if it last saw it there
                    self.guide_offset = (ROBOT_RADIUS + BALL_RADIUS, 0.0)

    def _front_running(self, stamp):
        return self.front_stamp is not None and abs(stamp - self.front_stamp) <= FRONT_RUNNING

    def _front_holds(self, stamp):
        """Return True while a close front sighting is recent enough to keep the overhead camera's ball estimate out."""
        return (self.front_ball is not None and math.hypot(*self.front_ball) <= FRONT_TRUST
                and stamp - self.front_ball_stamp <= FRONT_HOLD)

    def observe_front(self, stamp, ball=None):
        """Take one front-camera frame. `ball` is the ball's center relative to the robot, (forward, left) in meters from the middle of the axle, or None if the frame did not show it.

        Within FRONT_TRUST the sighting is the ball's position: it goes through the robot's estimated pose into the field frame and counts as a fresh ball observation, so a
        ball the robot hides from the overhead camera is still seen. For FRONT_HOLD after it, the overhead camera's ball estimate is left out, since its error relative to the
        robot is the tag's error, which is what put the ball in the middle of the V while it rode a corner (Lemon, Dec 9). Farther out the overhead camera keeps the ball.

        The front camera always sees a ball in the V. So after FRONT_MISSES frames without the ball, a ball carried in the guide has slipped out: the carry stops and the
        ball stays where it was last seen. A sighting more than FRONT_JUMP from the last one waits for a second that agrees, so one stray blob does not move the ball.
        """
        if not math.isfinite(stamp):
            raise ValueError("nonfinite front camera time")
        if self.front_stamp is not None and stamp <= self.front_stamp:
            return
        self.front_stamp = stamp
        if ball is None:
            self.front_misses += 1
            if self.front_misses >= FRONT_MISSES:
                self.front_ball = None
                self.guide_offset = None
            return
        point = np.asarray(ball, float)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError("invalid front camera ball")
        self.front_misses = 0
        if (self.front_ball is not None and stamp - self.front_ball_stamp <= FRONT_HOLD
                and np.linalg.norm(point - self.front_ball) > FRONT_JUMP):
            pending, self.front_pending = self.front_pending, point
            if pending is None or np.linalg.norm(point - pending) > FRONT_JUMP / 2:
                return
        self.front_pending = None
        self.front_ball, self.front_ball_stamp = (float(point[0]), float(point[1])), stamp
        robot = self._robot_at(stamp)
        if math.hypot(*point) > FRONT_TRUST or robot is None or stamp <= self.ball_stamp:
            return
        c, s = math.cos(robot.theta), math.sin(robot.theta)
        field = np.array([robot.x + c * point[0] - s * point[1], robot.y + s * point[0] + c * point[1]])
        self._observe_ball(stamp, field, robot, "front")

    def _robot_at(self, stamp):
        """The robot's estimated pose at `stamp`, moved on by odometry from the last fix, or None without a recent fix.

        A frame taken a little before the last fix uses the fix: the two cameras' frames interleave, and the robot moves a centimeter or so between them.
        """
        if self.robot is None or not -FRONT_HOLD <= stamp - self.robot_stamp <= self.limits.robot_prediction_timeout:
            return None
        if stamp <= self.robot_stamp + 1e-6:
            return self.robot
        return self._dead_reckon(stamp) or self.robot

    def _check_heading(self, stamp, robot):
        """While the robot drives straight forward, compare the tag's heading with the direction the tag moves, and keep a running estimate of the difference.

        A wrong tags.mounting_yaw makes the robot think the ball sits in the middle of the V when it is on a corner, and push off-line (Lemon, Dec 9: IMG_1302, IMG_1111).
        """
        velocity = self._velocity(stamp)
        if velocity is None or velocity[0] < TRACK_SPEED or abs(velocity[1]) > TRACK_TURN:
            self.track = []
            return
        self.track = [row for row in self.track if row[0] >= stamp - TRACK_SECONDS] + [(stamp, robot)]
        first = self.track[0][1]
        dx, dy = robot.x - first.x, robot.y - first.y
        if math.hypot(dx, dy) < TRACK_DISTANCE:
            return
        heading = math.atan2(sum(math.sin(r.theta) for _, r in self.track), sum(math.cos(r.theta) for _, r in self.track))
        error = wrap(math.atan2(dy, dx) - heading)
        self.heading_error = error if self.heading_error is None else wrap(self.heading_error + 0.2 * wrap(error - self.heading_error))
        self.track = [self.track[-1]]

    def _observe_robot(self, stamp, robot):
        """Blend a camera fix of the robot with the odometry prediction, or drop it as a glitch."""
        self._check_heading(stamp, robot)
        predicted = None
        if self.smooth and self.robot is not None and fresh(self.robot_stamp, stamp, self.limits.robot_prediction_timeout):
            predicted = self._dead_reckon(stamp)
        if predicted is None:
            self.robot, self.robot_stamp, self.camera_robot, self.glitches = robot, stamp, robot, []
            return
        dx, dy = robot.x - predicted.x, robot.y - predicted.y
        turn = wrap(robot.theta - predicted.theta)
        if math.hypot(dx, dy) > GLITCH_DISTANCE or abs(turn) > GLITCH_ANGLE:
            agree = [g for g in self.glitches if math.hypot(g.x - robot.x, g.y - robot.y) <= GLITCH_DISTANCE / 2 and abs(wrap(g.theta - robot.theta)) <= GLITCH_ANGLE / 2]
            self.glitches = agree + [robot]
            if len(self.glitches) < RELOCK_AFTER:
                return  # keep predicting from the last good fix
            self.robot, self.robot_stamp, self.camera_robot, self.glitches = robot, stamp, robot, []
            return
        self.glitches = []
        self.robot = Pose2D(predicted.x + POSITION_GAIN * dx, predicted.y + POSITION_GAIN * dy, wrap(predicted.theta + HEADING_GAIN * turn))
        self.robot_stamp, self.camera_robot = stamp, robot

    def _dead_reckon(self, stamp):
        """The last robot fix moved forward to `stamp` with odometry and the IMU, or None if they have a gap."""
        robot = self.robot
        if stamp <= self.robot_stamp + 1e-6:
            return robot
        if self._velocity(stamp) is None:
            return None
        boundaries = sorted(
            {self.robot_stamp, stamp, *(row[0] for history in self.motion.values() for row in history if self.robot_stamp < row[0] < stamp)}
        )
        for a, b in itertools.pairwise(boundaries):
            twist = self._velocity(a)
            if twist is None:
                return None
            robot = integrate(robot, *twist, b - a)
        return robot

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
                moved = self._dead_reckon(stamp)
                if moved is None:
                    reason = "gap in odometry support"
                else:
                    robot = moved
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
            robot_observed_pose=self.camera_robot,
            robot_velocity=velocity or (0, 0),
            defender=self.defender,
            robot_observed_stamp=self.robot_stamp,
            ball_observed_stamp=self.ball_stamp,
            front_stamp=self.front_stamp,
            front_ball=self.front_ball,
        )
