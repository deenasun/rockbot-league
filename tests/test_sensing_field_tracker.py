import cv2
import numpy as np

from rockbot.field import (
    BALL_RADIUS,
    CORNER_TAG_IDS,
    CORNER_TAG_POSITIONS,
    CORNER_TAG_SIZE,
    DEFENDER_TAG_ID,
    ROBOT_TAG_HEIGHT,
    ROBOT_TAG_ID,
    ROBOT_TAG_SIZE,
    TAG_DICTIONARY,
    wrap_angle,
)
from rockbot.sensing import field_tracker

WIDTH, HEIGHT = 1280, 720
CAMERA_MATRIX = np.array([[997.1, 0.0, 620.3], [0.0, 1000.6, 401.6], [0.0, 0.0, 1.0]])
C922_DISTORTION = np.array([0.0752, -0.1364, 0.0111, -0.0016, 0.0])


def look_at(camera, target, yaw=0.0):
    """Rotation vector and translation (field to camera) for a camera at `camera` looking at `target`."""
    forward = (target - camera) / np.linalg.norm(target - camera)
    right = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    right = right - (right @ forward) * forward
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.array([right, down, forward])
    rotation_vector, _ = cv2.Rodrigues(rotation)
    return rotation_vector, -rotation @ camera


def square_corners(center, heading, size, height):
    """Tag corners in ArUco order with the tag's top edge toward `heading`."""
    up = np.array([np.cos(heading), np.sin(heading)])
    right = np.array([np.sin(heading), -np.cos(heading)])
    half = size / 2
    corners = [center + half * up - half * right, center + half * up + half * right,
               center - half * up + half * right, center - half * up - half * right]
    return np.column_stack([np.array(corners), np.full(4, height)])


def draw_tag(image, tag_id, center, heading, size, height, rotation_vector, translation):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, TAG_DICTIONARY))
    side = 120
    if hasattr(cv2.aruco, "generateImageMarker"):
        marker = cv2.aruco.generateImageMarker(dictionary, tag_id, side)
    else:
        marker = cv2.aruco.drawMarker(dictionary, tag_id, side)
    marker = cv2.cvtColor(marker, cv2.COLOR_GRAY2RGB)
    paper, _ = cv2.projectPoints(square_corners(center, heading, size * 1.4, height), rotation_vector, translation,
                                 CAMERA_MATRIX, None)
    cv2.fillConvexPoly(image, np.round(paper.reshape(-1, 2)).astype(np.int32), (255, 255, 255))
    pixels, _ = cv2.projectPoints(square_corners(center, heading, size, height), rotation_vector, translation,
                                  CAMERA_MATRIX, None)
    source = np.array([[-0.5, -0.5], [side - 0.5, -0.5], [side - 0.5, side - 0.5], [-0.5, side - 0.5]],
                      dtype=np.float32)
    warp = cv2.getPerspectiveTransform(source, pixels.reshape(-1, 2).astype(np.float32))
    cv2.warpPerspective(marker, warp, (WIDTH, HEIGHT), dst=image, flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_TRANSPARENT)


def render_overhead(robot, defender, ball, camera=(0.04, -0.06, 2.8), yaw=0.05, distortion=None):
    camera = np.array(camera)
    rotation_vector, translation = look_at(camera, np.array([0.0, 0.0, 0.0]), yaw)
    image = np.full((HEIGHT, WIDTH, 3), (70, 110, 80), dtype=np.uint8)
    for tag_id, position in zip(CORNER_TAG_IDS, CORNER_TAG_POSITIONS):
        draw_tag(image, tag_id, position, 0.0, CORNER_TAG_SIZE, 0.0, rotation_vector, translation)
    for tag_id, pose in ((ROBOT_TAG_ID, robot), (DEFENDER_TAG_ID, defender)):
        if pose is None:
            continue
        body, _ = cv2.projectPoints(np.array([[pose[0], pose[1], ROBOT_TAG_HEIGHT]]), rotation_vector, translation,
                                    CAMERA_MATRIX, None)
        cv2.circle(image, tuple(np.round(body.reshape(2)).astype(int)), 95, (40, 40, 40), -1)
        draw_tag(image, tag_id, np.array(pose[:2]), pose[2], ROBOT_TAG_SIZE, ROBOT_TAG_HEIGHT, rotation_vector,
                 translation)
    rotation, _ = cv2.Rodrigues(rotation_vector)
    depth = (rotation @ np.array([ball[0], ball[1], BALL_RADIUS]) + translation)[2]
    center, _ = cv2.projectPoints(np.array([[ball[0], ball[1], BALL_RADIUS]]), rotation_vector, translation,
                                  CAMERA_MATRIX, None)
    radius = int(round(CAMERA_MATRIX[0, 0] * BALL_RADIUS / depth))
    cv2.circle(image, tuple(np.round(center.reshape(2)).astype(int)), radius, (255, 110, 0), -1, cv2.LINE_AA)
    if distortion is not None:
        image = distort(image, distortion)
    return image


def distort(image, distortion):
    """Resample an ideal pinhole image as the lens with these coefficients would see it."""
    columns, rows = np.meshgrid(np.arange(WIDTH, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32))
    pixels = np.stack([columns.ravel(), rows.ravel()], axis=1).reshape(-1, 1, 2)
    ideal = cv2.undistortPoints(pixels, CAMERA_MATRIX, distortion, P=CAMERA_MATRIX).reshape(HEIGHT, WIDTH, 2)
    return cv2.remap(image, ideal[..., 0], ideal[..., 1], cv2.INTER_LINEAR)


ROBOT = np.array([0.45, 0.28, 0.7])
DEFENDER = np.array([0.7, -0.3, 2.9])
BALL = np.array([-0.35, -0.42])


def check_result(result, position_tolerance, ball_tolerance):
    assert result["robot"] is not None and result["defender"] is not None and result["ball"] is not None
    assert np.hypot(*(result["robot"][:2] - ROBOT[:2])) < position_tolerance
    assert abs(wrap_angle(result["robot"][2] - ROBOT[2])) < np.radians(1.5)
    assert np.hypot(*(result["defender"][:2] - DEFENDER[:2])) < position_tolerance
    assert abs(wrap_angle(result["defender"][2] - DEFENDER[2])) < np.radians(1.5)
    assert np.hypot(*(result["ball"] - BALL)) < ball_tolerance


def test_locates_robot_defender_and_ball():
    image = render_overhead(ROBOT, DEFENDER, BALL)
    result = field_tracker.locate(image, CAMERA_MATRIX)
    assert set(CORNER_TAG_IDS) <= set(result["tags"])
    assert abs(result["calibration"]["camera"][2] - 2.8) < 0.02
    check_result(result, position_tolerance=0.005, ball_tolerance=0.008)


def test_locates_through_lens_distortion():
    image = render_overhead(ROBOT, DEFENDER, BALL, distortion=C922_DISTORTION)
    result = field_tracker.locate(image, CAMERA_MATRIX, C922_DISTORTION)
    check_result(result, position_tolerance=0.006, ball_tolerance=0.01)


def test_tag_height_matters():
    image = render_overhead(ROBOT, DEFENDER, BALL)
    tags = field_tracker.detect_tags(image)
    calibration = field_tracker.calibrate(tags, CAMERA_MATRIX)
    floor_only = field_tracker.to_field(field_tracker.tag_center(tags[ROBOT_TAG_ID]), calibration["homography"])[0]
    assert np.hypot(*(floor_only - ROBOT[:2])) > 0.03


def test_keeps_calibration_when_a_corner_is_covered():
    image = render_overhead(ROBOT, None, BALL)
    calibration = field_tracker.locate(image, CAMERA_MATRIX)["calibration"]
    tags = field_tracker.detect_tags(image)
    corner = np.round(tags[CORNER_TAG_IDS[0]]).astype(np.int32)
    cv2.fillConvexPoly(image, corner, (70, 110, 80))
    assert field_tracker.locate(image, CAMERA_MATRIX)["calibration"] is None
    result = field_tracker.locate(image, CAMERA_MATRIX, calibration=calibration)
    assert result["defender"] is None
    assert np.hypot(*(result["robot"][:2] - ROBOT[:2])) < 0.005


def test_tag_center_is_the_projected_center():
    rotation_vector, translation = look_at(np.array([0.5, 0.4, 1.0]), np.array([0.0, 0.0, 0.0]))
    corners, _ = cv2.projectPoints(square_corners(np.array([0.0, 0.0]), 0.3, 0.3, 0.0), rotation_vector, translation,
                                   CAMERA_MATRIX, None)
    center, _ = cv2.projectPoints(np.zeros((1, 3)), rotation_vector, translation, CAMERA_MATRIX, None)
    assert np.allclose(field_tracker.tag_center(corners.reshape(4, 2)), center.reshape(2), atol=1e-6)


def test_ignores_orange_outside_the_field():
    image = render_overhead(ROBOT, DEFENDER, BALL)
    cv2.rectangle(image, (0, 0), (60, 300), (255, 110, 0), -1)
    result = field_tracker.locate(image, CAMERA_MATRIX)
    assert np.hypot(*(result["ball"] - BALL)) < 0.008


def test_ball_center_survives_partial_cover():
    image = render_overhead(ROBOT, DEFENDER, BALL)
    pixel = field_tracker.find_ball(image)
    column, row = int(pixel[0]), int(pixel[1])
    cv2.rectangle(image, (column + 8, row - 40), (column + 40, row + 40), (40, 40, 40), -1)
    result = field_tracker.locate(image, CAMERA_MATRIX)
    assert np.hypot(*(result["ball"] - BALL)) < 0.004
