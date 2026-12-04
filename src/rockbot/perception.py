"""Color perception and ArUco field localization using an overhead camera."""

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
from .types import Pose2D, State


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


class Tracker:
    def __init__(self, config):
        self.cfg = config
        dictionary = getattr(cv2.aruco, config["tags"]["dictionary"])
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dictionary))
        self.previous = None
        self.latest_stamp = -math.inf

    def invalid(self, stamp, reason):
        self.previous = None
        return State(
            stamp,
            Pose2D(0, 0, 0),
            (0, 0),
            (0, 0),
            ((0, 0), (0, 0)),
            False,
            reason,
            self.cfg["field"]["frame"],
        )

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
        image = cv2.undistort(image, k, np.asarray(cfg["camera"]["distortion"], float))
        corners, ids, _ = self.detector.detectMarkers(image)
        detected = (
            {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}
        )
        required = [*cfg["field"]["corner_ids"], cfg["tags"]["robot_id"]]
        if any(i not in detected for i in required):
            return self.invalid(stamp, "missing field or robot tag")
        pixels = np.array([detected[i].mean(axis=0) for i in cfg["field"]["corner_ids"]])
        field = np.array(cfg["field"]["corner_xy"], float)
        try:
            h = field_homography(pixels, field)
            camera = camera_center_from_ground(pixels, field, k)
            tag_ground = project_points(h, detected[cfg["tags"]["robot_id"]])
            tag = correct_height(tag_ground, camera, cfg["tags"]["robot_height"])
            robot = marker_pose(tag, cfg["tags"]["mounting_yaw"], cfg["tags"]["offset_xy"])
            balls = color_blobs(image, ColorRange.from_dict(cfg["ball"]))
            goals = color_blobs(image, ColorRange.from_dict(cfg["goal"]))
            # Exclude unrelated colored objects outside the marked field.
            width, height = cfg["field"]["width"], cfg["field"]["height"]
            balls = [
                b for b in balls if self._inside(project_points(h, [b.center])[0], width, height)
            ]
            goals = [
                g for g in goals if self._inside(project_points(h, [g.center])[0], width, height)
            ]
            if len(balls) != 1 or len(goals) != 2:
                return self.invalid(stamp, "need exactly one ball and two colored goal patches")
            ball = correct_height(
                project_points(h, [balls[0].center]), camera, cfg["ball"]["radius"]
            )[0]
            goal = project_points(h, [g.center for g in goals])
            goal = goal[np.argsort(goal[:, 1])]
            span = np.linalg.norm(goal[1] - goal[0])
            if not cfg["goal"]["min_width"] <= span <= cfg["goal"]["max_width"]:
                return self.invalid(stamp, "goal width outside configured range")
            velocity = (0.0, 0.0)
            if self.previous is not None and 0 < stamp - self.previous.stamp <= 0.3:
                velocity = tuple((ball - self.previous.ball) / (stamp - self.previous.stamp))
            state = State(
                stamp,
                robot,
                tuple(ball),
                velocity,
                tuple(map(tuple, goal)),
                frame=cfg["field"]["frame"],
            )
            if not state.finite() or not self._inside((robot.x, robot.y), width, height):
                return self.invalid(stamp, "invalid robot location")
            self.previous = state
            return state
        except (ValueError, cv2.error) as exc:
            return self.invalid(stamp, str(exc))

    @staticmethod
    def _inside(point, width, height):
        return 0 <= point[0] <= width and 0 <= point[1] <= height
