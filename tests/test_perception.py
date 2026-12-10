import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from rockbot_core.config import load_config
from rockbot_core.geometry import correct_height, field_homography, marker_pose, project_points
from rockbot_core.perception import FIELD_FRAMES, ColorRange, Tracker, color_blobs


def test_oblique_camera_maps_reference_points_to_meters():
    pixels = [(20, 20), (240, 35), (300, 250), (0, 250)]
    world = [(0, 0), (2, 0), (2, 2), (0, 2)]
    h = field_homography(pixels, world)
    assert project_points(h, pixels) == pytest.approx(np.array(world), abs=1e-6)


def test_collinear_calibration_is_rejected():
    with pytest.raises(ValueError):
        field_homography([(0, 0), (1, 0), (2, 0), (3, 0)], [(0, 0), (2, 0), (2, 2), (0, 2)])


def test_raised_tag_is_corrected_along_camera_ray():
    assert correct_height(np.array([[2.0, 2.0]]), (1, 1, 2), 0.4) == pytest.approx(
        np.array([[1.8, 1.8]])
    )
    with pytest.raises(ValueError):
        correct_height(np.array([[2.0, 2.0]]), (1, 1, 0.2), 0.4)


def test_marker_top_edge_defines_forward_with_mounting_offset():
    pose = marker_pose(np.array([[0, 1], [2, 1], [2, -1], [0, -1]]), 0, (0, 0))
    assert (pose.x, pose.y, pose.theta) == pytest.approx((1, 0, math.pi / 2))


def test_hsv_wraparound_finds_red_and_rejects_small_speck():
    image = np.zeros((100, 100, 3), np.uint8)
    cv2.circle(image, (50, 60), 12, (0, 0, 255), -1)
    image[5, 5] = (0, 0, 255)
    blobs = color_blobs(image, ColorRange((170, 100, 80), (10, 255, 255), 50))
    assert len(blobs) == 1
    assert blobs[0].center == pytest.approx((50, 60), abs=0.2)


def test_missing_calibration_or_detection_is_explicitly_invalid():
    cfg = load_config("config/field.yaml")
    tracker = Tracker(cfg)
    state = tracker.update(np.zeros((480, 640, 3), np.uint8), 10.0)
    assert not state.valid
    assert state.stamp == 10.0
    assert state.reason


def test_invalid_images_do_not_erase_timestamp_high_water_mark():
    cfg = load_config("config/field.yaml")
    tracker = Tracker(cfg)
    image = np.zeros((480, 640, 3), np.uint8)
    tracker.update(image, 10.0)
    assert tracker.update(image, 9.9).reason == "nonmonotonic image timestamp"


def test_inconsistent_field_config_rejected(tmp_path):
    f = tmp_path / "bad.yaml"
    f.write_text("field:\n  width: -1\n")
    with pytest.raises(ValueError):
        load_config(f)


def synthetic_frame():
    cfg = load_config("config/field.yaml")
    cfg["camera"].update(
        matrix=[[600.0, 0.0, 400.0], [0.0, 600.0, 400.0], [0.0, 0.0, 1.0]], image_size=[800, 800]
    )
    cfg["field"].update(corner_ids=[0, 1, 2, 3], corner_xy=[[-1, -1], [1, -1], [1, 1], [-1, 1]])
    cfg["tags"].update(
        dictionary="DICT_4X4_50", robot_id=10, defender_id=None, mounting_yaw=0.0, offset_xy=[0, 0]
    )
    image = np.full((800, 800, 3), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for marker_id, (u, v) in {
        0: (100, 700),
        1: (700, 700),
        2: (700, 100),
        3: (100, 100),
        10: (250, 400),
    }.items():
        marker = cv2.aruco.generateImageMarker(dictionary, marker_id, 80)
        image[v - 40 : v + 40, u - 40 : u + 40] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    cv2.circle(image, (400, 400), 12, (0, 100, 255), -1)
    cv2.circle(image, (640, 490), 10, (255, 0, 0), -1)
    cv2.circle(image, (640, 310), 10, (255, 0, 0), -1)
    return cfg, image


def warmed_up(cfg, image):
    """A tracker that has seen FIELD_FRAMES - 1 frames, so its next frame finishes measuring the field."""
    tracker = Tracker(cfg)
    for k in range(FIELD_FRAMES - 1):
        state = tracker.update(image, 9.0 + 0.01 * k)
        assert not state.valid and "measuring the field" in state.reason
    return tracker


def test_complete_frame_and_cached_geometry():
    cfg, image = synthetic_frame()
    tracker = warmed_up(cfg, image)
    result = tracker.update(image, 10.0)
    assert result.valid, result.reason
    assert result.ball == pytest.approx((0, 0), abs=0.01)
    assert (result.robot.x, result.robot.y, result.robot.theta) == pytest.approx(
        (-0.4475, 0, math.pi / 2), abs=0.01
    )
    assert result.goal[0] == pytest.approx((0.8, -0.3), abs=0.01)
    assert result.goal[1] == pytest.approx((0.8, 0.3), abs=0.01)
    image[:150] = 255
    image[650:] = 255
    image[280:520, 620:670] = 255
    cached = tracker.update(image, 10.1)
    assert cached.valid, cached.reason
    assert cached.goal == result.goal
    tracker.reset()
    assert not tracker.update(image, 10.2).valid


def test_independent_camera_detections_and_bounded_occlusion():
    cfg, image = synthetic_frame()
    tracker = warmed_up(cfg, image)
    assert tracker.update(image, 10).valid
    tracker.update_odometry(10, 0.1, 0)
    image[350:450, 200:300] = 255
    predicted = tracker.update(image, 10.1)
    assert predicted.valid, predicted.reason
    assert predicted.robot_observed_stamp == 10
    assert predicted.ball_observed_stamp == 10.1
    assert not tracker.predict(10.8).valid


@pytest.mark.parametrize(
    "tags",
    [
        {"defender_id": 1},  # same as a corner tag
        {"defender_id": 4},  # same as the robot tag
        {"robot_id": 50},  # outside DICT_5X5_50
    ],
)
def test_tag_ids_must_differ_and_exist_in_the_dictionary(tmp_path, tags):
    cfg = yaml.safe_load(Path("config/field.yaml").read_text())
    cfg["tags"].update(tags)
    path = tmp_path / "field.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        load_config(path)


def test_a_field_tag_hidden_for_a_while_is_measured_from_other_frames(tmp_path):
    cfg, image = synthetic_frame()
    hidden = image.copy()
    hidden[60:140, 60:140] = 255  # tag 3 covered, say by the robot passing in front of it
    tracker = Tracker(cfg)
    stamp = 9.0
    for k in range(FIELD_FRAMES):  # alternate: tag 3 is seen in only half the frames
        for frame in (hidden, image):
            stamp += 0.01
            state = tracker.update(frame, stamp)
    assert state.valid, state.reason


def test_a_field_tag_hidden_all_session_falls_back_to_the_saved_measurement(tmp_path):
    from rockbot_core.perception import SAVED_AFTER

    cfg, image = synthetic_frame()
    saved = tmp_path / "field_measurement.local.json"
    first = Tracker(cfg, str(saved))
    for k in range(FIELD_FRAMES):
        state = first.update(image, 9.0 + 0.01 * k)
    assert state.valid and saved.exists()
    hidden = image.copy()
    hidden[60:140, 60:140] = 255  # tag 3 never seen this session
    second = Tracker(cfg, str(saved))
    for k in range(SAVED_AFTER - 1):
        assert not second.update(hidden, 9.0 + 0.01 * k).valid
    state = second.update(hidden, 9.0 + 0.01 * SAVED_AFTER)
    assert state.valid, state.reason
    assert (state.robot.x, state.robot.y) == pytest.approx((-0.4475, 0), abs=0.01)
    # without a saved measurement it keeps waiting and names the missing tag
    third = Tracker(cfg)
    for k in range(SAVED_AFTER + 5):
        state = third.update(hidden, 9.0 + 0.01 * k)
    assert not state.valid and "[3]" in state.reason
