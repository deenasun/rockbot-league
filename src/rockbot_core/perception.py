"""Find the ball by color and the robot and field by ArUco markers in the overhead camera image."""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import (
    camera_center_from_ground,
    correct_height,
    field_homography,
    marker_pose,
    project_points,
)


@dataclass(frozen=True)
class ColorRange:
    lower: tuple
    upper: tuple
    min_area: float = 30.0
    min_circularity: float = 0.0

    def __post_init__(self):
        if len(self.lower) != 3 or len(self.upper) != 3:
            raise ValueError("HSV bounds need three channels")
        for values in (self.lower, self.upper):
            if any(not 0 <= x <= m for x, m in zip(values, (179, 255, 255))):
                raise ValueError("HSV outside OpenCV range")
        if self.min_area <= 0 or not 0 <= self.min_circularity <= 1:
            raise ValueError("invalid contour filter")

    @classmethod
    def from_dict(cls, cfg):
        return cls(
            tuple(cfg["lower"]),
            tuple(cfg["upper"]),
            cfg["min_area"],
            cfg.get("min_circularity", 0.0),
        )


@dataclass(frozen=True)
class Blob:
    center: tuple[float, float]
    area: float


def color_blobs(image, color):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lo, hi = np.array(color.lower, np.uint8), np.array(color.upper, np.uint8)
    if lo[0] > hi[0]:
        mask = cv2.inRange(hsv, lo, np.array([179, hi[1], hi[2]], np.uint8))
        mask |= cv2.inRange(hsv, np.array([0, lo[1], lo[2]], np.uint8), hi)
    else:
        mask = cv2.inRange(hsv, lo, hi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if area < color.min_area or perimeter <= 0:
            continue
        if 4 * math.pi * area / perimeter**2 < color.min_circularity:
            continue
        m = cv2.moments(contour)
        blobs.append(Blob((m["m10"] / m["m00"], m["m01"] / m["m00"]), area))
    return sorted(blobs, key=lambda b: b.area, reverse=True)


def detector_parameters():
    """ArUco settings that find small or dim tags; the defaults missed the robot tag in the lab frames."""
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 63
    params.adaptiveThreshWinSizeStep = 4
    params.minMarkerPerimeterRate = 0.01
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return params


def darken(image, gamma):
    """Gray copy with the mid-tones pushed down, so tag ink that the camera washes out to gray reads as black."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    table = (255 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
    return cv2.LUT(gray, table)


class Tracker:
    """Track the robot and ball from camera images, filling gaps with the robot's own motion sensors.

    The field calibration is computed once and reused, so call `reset` after moving the camera or the goal.

    Pass `update` the time the image was taken. Pass `predict` the time you want an estimate for. The odometry and IMU updates take the robot's own forward speed in m/s and turning rate in rad/s, not an odometry position, which would be in a different coordinate frame.
    """

    def __init__(self, config):
        from .config import limits_from_config
        from .estimation import Estimator

        self.cfg = config
        dictionary = getattr(cv2.aruco, config["tags"]["dictionary"])
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(dictionary), detector_parameters()
        )
        self.estimator = Estimator(limits_from_config(config), config["field"]["frame"])
        self.reset()

    def reset(self):
        self.h = self.camera = self.goal = None
        self.latest_stamp = -math.inf
        self.estimator.reset()

    def invalid(self, stamp, reason):
        from dataclasses import replace

        return replace(self.estimator.predict(stamp), valid=False, reason=reason)

    def predict(self, stamp):
        return self.estimator.predict(stamp)

    def update_odometry(self, stamp, linear, angular):
        return self.estimator.update_odometry(stamp, linear, angular)

    def update_imu(self, stamp, angular):
        return self.estimator.update_imu(stamp, angular)

    def update(self, image, stamp):
        cfg = self.cfg
        if not math.isfinite(stamp):
            return self.invalid(stamp, "nonfinite image timestamp")
        if stamp <= self.latest_stamp:
            return self.invalid(stamp, "nonmonotonic image timestamp")
        self.latest_stamp = stamp
        if cfg["camera"]["matrix"] is None:
            return self.invalid(stamp, "camera intrinsics not calibrated")
        if tuple(image.shape[1::-1]) != tuple(cfg["camera"]["image_size"]):
            return self.invalid(stamp, "image resolution differs from calibration")
        k = np.asarray(cfg["camera"]["matrix"], dtype=float)
        try:
            image = cv2.undistort(image, k, np.asarray(cfg["camera"]["distortion"], float))
            corners, ids, _ = self.detector.detectMarkers(
                darken(image, cfg["tags"].get("gamma", 3.0))
            )
            detected = (
                {}
                if ids is None
                else {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}
            )
            corner_ids = cfg["field"]["corner_ids"]
            if self.h is None:
                if any(i not in detected for i in corner_ids):
                    return self.invalid(stamp, "waiting for four field tags")
                pixels = np.array([detected[i].mean(axis=0) for i in corner_ids])
                field = np.array(cfg["field"]["corner_xy"], float)
                h = field_homography(pixels, field)
                camera = camera_center_from_ground(pixels, field, k)
                self.h, self.camera = h, camera
            h, camera = self.h, self.camera
            width, height = cfg["field"]["width"], cfg["field"]["height"]
            robot = defender = None
            for kind, tag_id in (
                ("robot", cfg["tags"]["robot_id"]),
                ("defender", cfg["tags"].get("defender_id")),
            ):
                if tag_id in detected:
                    tag = correct_height(
                        project_points(h, detected[tag_id]), camera, cfg["tags"]["robot_height"]
                    )
                    pose = marker_pose(tag, cfg["tags"]["mounting_yaw"], cfg["tags"]["offset_xy"])
                    if self._inside(
                        (pose.x, pose.y), width, height, cfg["limits"].get("goal_depth", 0.15)
                    ):
                        if kind == "robot":
                            robot = pose
                        else:
                            defender = (pose.x, pose.y)
            balls = color_blobs(image, ColorRange.from_dict(cfg["ball"]))
            balls = [
                b
                for b in balls
                if self._inside(project_points(h, [b.center])[0], width, height, 0.15)
            ]
            ball = (
                None
                if len(balls) != 1
                else correct_height(
                    project_points(h, [balls[0].center]), camera, cfg["ball"]["radius"]
                )[0]
            )
            if self.goal is None:
                goals = color_blobs(image, ColorRange.from_dict(cfg["goal"]))
                goals = [
                    g
                    for g in goals
                    if self._inside(project_points(h, [g.center])[0], width, height, 0.05)
                ]
                if len(goals) == 2:
                    goal = project_points(h, [g.center for g in goals])
                    goal = goal[np.argsort(goal[:, 1])]
                    span = np.linalg.norm(goal[1] - goal[0])
                    if cfg["goal"]["min_width"] <= span <= cfg["goal"]["max_width"]:
                        self.goal = tuple(map(tuple, goal))
            self.estimator.observe(stamp, robot=robot, ball=ball, goal=self.goal, defender=defender)
            if ball is None:
                self.estimator.ball_missing(stamp, camera, cfg["tags"]["robot_height"])
            return self.predict(stamp)
        except (ValueError, cv2.error) as exc:
            return self.invalid(stamp, str(exc))

    @staticmethod
    def _inside(point, width, height, goal_depth=0):
        return -width / 2 <= point[0] <= width / 2 + goal_depth and abs(point[1]) <= height / 2
