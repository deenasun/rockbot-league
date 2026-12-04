"""Overhead image to field coordinates: ArUco tags for the robot, the defender and the four field corners, and an
HSV threshold for the orange ball.

The corner tags give the floor homography (image to field, z = 0). A point above the floor, such as the tag on top
of a robot or the center of the ball, shows up where a floor point farther from the camera would. With the camera
position from solvePnP on the same corner tags, similar triangles slide it back toward the camera.
"""

import cv2
import numpy as np

from rockbot.field import (
    BALL_RADIUS,
    CORNER_TAG_IDS,
    CORNER_TAG_POSITIONS,
    DEFENDER_TAG_ID,
    FIELD_LENGTH,
    FIELD_WIDTH,
    ROBOT_TAG_HEIGHT,
    ROBOT_TAG_ID,
    TAG_DICTIONARY,
)

BALL_LOWER = (5, 120, 90)      # HSV, OpenCV hue runs 0 to 179 and orange sits near 10 to 20
BALL_UPPER = (25, 255, 255)
BALL_MIN_AREA = 10             # pixels
FIELD_MARGIN = 0.2             # m around the field (and the goal) where the ball can be


def detector_parameters():
    """Sub-pixel corners with a small window: a robot's tag is only about 35 pixels across."""
    if hasattr(cv2.aruco, "DetectorParameters_create"):
        parameters = cv2.aruco.DetectorParameters_create()
    else:
        parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    parameters.cornerRefinementWinSize = 3
    return parameters


def make_detector():
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, TAG_DICTIONARY))
    if hasattr(cv2.aruco, "ArucoDetector"):
        return cv2.aruco.ArucoDetector(dictionary, detector_parameters())
    # OpenCV before 4.7 (the lab machines) has no ArucoDetector, only the module functions
    return dictionary


def detect_tags(image, detector=None):
    """{tag id: (4, 2) corner pixels}, corners in ArUco order: top left, top right, bottom right, bottom left."""
    if detector is None:
        detector = make_detector()
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    if hasattr(detector, "detectMarkers"):
        corners, ids, _ = detector.detectMarkers(gray)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(gray, detector, parameters=detector_parameters())
    tags = {}
    if ids is not None:
        for tag_corners, tag_id in zip(corners, ids.flatten()):
            tags[int(tag_id)] = tag_corners.reshape(4, 2).astype(np.float64)
    return tags


def camera_matrix_from_fov(width, height, fovy_degrees):
    """Pinhole camera matrix for a renderer with square pixels and the principal point at the image center."""
    focal = (height / 2) / np.tan(np.radians(fovy_degrees) / 2)
    return np.array([[focal, 0.0, (width - 1) / 2], [0.0, focal, (height - 1) / 2], [0.0, 0.0, 1.0]])


def undistort(pixels, camera_matrix, distortion=None):
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    if distortion is None or not np.any(distortion):
        return pixels
    points = cv2.undistortPoints(pixels.reshape(-1, 1, 2), camera_matrix, np.asarray(distortion, dtype=np.float64),
                                 P=camera_matrix)
    return points.reshape(-1, 2)


def tag_center(corners):
    """Where the tag's diagonals cross, which is its true center under perspective."""
    p0, p1, p2, p3 = corners
    matrix = np.column_stack([p2 - p0, p1 - p3])
    s, _ = np.linalg.solve(matrix, p1 - p0)
    return p0 + s * (p2 - p0)


def calibrate(tags, camera_matrix):
    """Floor homography and camera position (x, y, z) from the four corner tags, or None if one is missing.

    The tag corners must already be undistorted.
    """
    if not all(tag_id in tags for tag_id in CORNER_TAG_IDS):
        return None
    pixels = np.array([tag_center(tags[tag_id]) for tag_id in CORNER_TAG_IDS])
    homography, _ = cv2.findHomography(pixels, CORNER_TAG_POSITIONS)
    floor_points = np.column_stack([CORNER_TAG_POSITIONS, np.zeros(len(CORNER_TAG_IDS))])
    _, rotation_vector, translation = cv2.solvePnP(floor_points, pixels, camera_matrix, None)
    rotation, _ = cv2.Rodrigues(rotation_vector)
    camera = -rotation.T @ translation.flatten()
    return {"homography": homography, "camera": camera}


def to_field(pixels, homography):
    """Undistorted pixels to floor points (z = 0) in the field frame."""
    points = cv2.perspectiveTransform(np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2), homography)
    return points.reshape(-1, 2)


def raise_to_height(floor_points, camera, height):
    """The points at this height that the camera sees exactly where it sees floor_points.

    The ray from the camera through a point at height h reaches the floor camera_z / (camera_z - h) times as far
    from the camera's foot, so the point itself is that much closer.
    """
    scale = (camera[2] - height) / camera[2]
    return camera[:2] + scale * (np.asarray(floor_points, dtype=np.float64) - camera[:2])


def tag_pose(corners, calibration, height):
    """(x, y, theta) of a tag lying flat at this height; theta points from the tag's bottom edge to its top edge."""
    points = raise_to_height(to_field(corners, calibration["homography"]), calibration["camera"], height)
    center = points.mean(axis=0)
    forward = (points[0] + points[1]) - (points[2] + points[3])
    return np.array([center[0], center[1], np.arctan2(forward[1], forward[0])])


def field_mask(calibration, image_shape, margin=FIELD_MARGIN):
    """255 inside the field plus the margin, as seen in the image, 0 elsewhere."""
    half_length = FIELD_LENGTH / 2 + margin
    half_width = FIELD_WIDTH / 2 + margin
    corners = np.array([[-half_length, -half_width], [half_length, -half_width],
                        [half_length, half_width], [-half_length, half_width]])
    pixels = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), np.linalg.inv(calibration["homography"]))
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(pixels.reshape(-1, 2)).astype(np.int32)], 255)
    return mask


def find_ball(image, mask=None, lower=BALL_LOWER, upper=BALL_UPPER, min_area=BALL_MIN_AREA):
    """Pixel center of the largest orange blob, or None.

    The center is that of the smallest circle around the blob, not its centroid: when the robot or the goal's
    crossbar hides part of the ball, the circle still sits on the whole ball as long as less than half is hidden.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    orange = cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
    if mask is not None:
        orange = cv2.bitwise_and(orange, mask)
    orange = cv2.morphologyEx(orange, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(orange)
    if count < 2:
        return None
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if stats[largest, cv2.CC_STAT_AREA] < min_area:
        return None
    rows, columns = np.nonzero(labels == largest)
    (x, y), _ = cv2.minEnclosingCircle(np.column_stack([columns, rows]).astype(np.float32))
    return np.array([x, y])


def locate(image, camera_matrix, distortion=None, calibration=None, detector=None, ball_lower=BALL_LOWER,
           ball_upper=BALL_UPPER):
    """Robot, defender and ball in the field frame from one overhead RGB image.

    Returns a dict: "robot" and "defender" as (x, y, theta) or None, "ball" as (x, y) or None, "tags" (ids seen) and
    "calibration" (the one passed in, or a new one from the corner tags when none was passed).
    """
    tags = {}
    for tag_id, corners in detect_tags(image, detector).items():
        tags[tag_id] = undistort(corners, camera_matrix, distortion)
    if calibration is None:
        calibration = calibrate(tags, camera_matrix)
    result = {"robot": None, "defender": None, "ball": None, "tags": sorted(tags), "calibration": calibration}
    if calibration is None:
        return result
    if ROBOT_TAG_ID in tags:
        result["robot"] = tag_pose(tags[ROBOT_TAG_ID], calibration, ROBOT_TAG_HEIGHT)
    if DEFENDER_TAG_ID in tags:
        result["defender"] = tag_pose(tags[DEFENDER_TAG_ID], calibration, ROBOT_TAG_HEIGHT)
    pixel = find_ball(image, field_mask(calibration, image.shape), ball_lower, ball_upper)
    if pixel is not None:
        floor = to_field(undistort(pixel, camera_matrix, distortion), calibration["homography"])
        result["ball"] = raise_to_height(floor, calibration["camera"], BALL_RADIUS)[0]
    return result
