"""Camera-to-field calibration and the motion math for a robot with two driven wheels."""

import math

import cv2
import numpy as np

from .types import Pose2D


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def field_homography(pixels, field):
    src, dst = (np.asarray(a, dtype=np.float64) for a in (pixels, field))
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise ValueError("exactly four ordered corner centers required")
    for a in (src, dst):
        if not np.isfinite(a).all() or abs(cv2.contourArea(a.astype(np.float32))) < 1e-5:
            raise ValueError("degenerate calibration")
        if not cv2.isContourConvex(a.astype(np.float32)):
            raise ValueError("corner order must follow the perimeter")
    h, _ = cv2.findHomography(src, dst, 0)
    if h is None or not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-12:
        raise ValueError("singular homography")
    return h


def project_points(h, points):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    homogeneous = np.column_stack([points, np.ones(len(points))]) @ h.T
    if not np.isfinite(homogeneous).all() or np.any(abs(homogeneous[:, 2]) < 1e-9):
        raise ValueError("point at projective horizon")
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def correct_height(ground_points, camera_center, object_height):
    """Find where camera rays meet the plane at the object's height, not the floor.

    A marker on top of the robot sits above the floor, so treating it as a floor point would put it in the wrong place.
    """
    c = np.asarray(camera_center, dtype=float)
    if c.shape != (3,) or not np.isfinite(c).all() or not 0 <= object_height < c[2]:
        raise ValueError("camera must be above the measured object height")
    return c[:2] + (np.asarray(ground_points) - c[:2]) * (1 - object_height / c[2])


def camera_center_from_ground(pixels, field, camera_matrix):
    xyz = np.column_stack([field, np.zeros(4)]).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        xyz,
        np.asarray(pixels, np.float64),
        camera_matrix,
        np.zeros(5),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise ValueError("camera pose estimation failed")
    rotation, _ = cv2.Rodrigues(rvec)
    center = (-rotation.T @ tvec).ravel()
    projected, _ = cv2.projectPoints(xyz, rvec, tvec, camera_matrix, np.zeros(5))
    if center[2] <= 0 or np.max(np.linalg.norm(projected.reshape(-1, 2) - pixels, axis=1)) > 5:
        raise ValueError("camera pose inconsistent with field calibration")
    return center


def marker_pose(corners, mounting_yaw=0.0, tag_offset=(0.0, 0.0)):
    center = np.mean(corners, axis=0)
    forward = np.mean(corners[:2], axis=0) - center
    theta = wrap(math.atan2(forward[1], forward[0]) + mounting_yaw)
    dx, dy = tag_offset
    return Pose2D(
        float(center[0] - dx * math.cos(theta) + dy * math.sin(theta)),
        float(center[1] - dx * math.sin(theta) - dy * math.cos(theta)),
        theta,
    )


def integrate(pose, linear, angular, dt):
    theta = pose.theta + angular * dt
    if abs(angular) < 1e-9:
        x = pose.x + linear * dt * math.cos(pose.theta)
        y = pose.y + linear * dt * math.sin(pose.theta)
    else:
        x = pose.x + linear / angular * (math.sin(theta) - math.sin(pose.theta))
        y = pose.y - linear / angular * (math.cos(theta) - math.cos(pose.theta))
    return Pose2D(x, y, wrap(theta))
