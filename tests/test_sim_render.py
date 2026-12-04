import cv2
import numpy as np
import pytest

from rockbot_core.field import (
    CORNER_TAG_IDS,
    CORNER_TAG_POSITIONS,
    DEFENDER_TAG_ID,
    ROBOT_TAG_HEIGHT,
    ROBOT_TAG_ID,
    TAG_DICTIONARY,
    wrap_angle,
)
from rockbot_core.sim.model import OVERHEAD_FOVY, OVERHEAD_HEIGHT
from rockbot_core.sim.world import CAMERAS, CHASE_SIDE_ANGLE, World


@pytest.fixture(scope="module")
def world():
    world = World(scene="defender", seed=0, cameras=CAMERAS)
    yield world
    world.close()


def detect_tags(frame):
    """Find the markers in an overhead frame. Returns {id: (center pixel, direction of the marker's top edge in field coordinates)}."""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, TAG_DICTIONARY))
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY))
    tags = {}
    for corner, tag_id in zip(corners, [] if ids is None else ids.ravel()):
        top_left, top_right, bottom_right, bottom_left = corner[0]
        up = (top_left + top_right) / 2 - (bottom_left + bottom_right) / 2
        tags[int(tag_id)] = (corner[0].mean(axis=0), np.arctan2(-up[1], up[0]))
    return tags


def overhead_pixel(x, y, z, width, height):
    focal = height / 2 / np.tan(np.radians(OVERHEAD_FOVY) / 2)
    depth = OVERHEAD_HEIGHT - z
    return np.array([width / 2 + focal * x / depth, height / 2 - focal * y / depth])


def test_every_camera_renders_a_frame_at_the_asked_size(world):
    world.reset()
    for camera in CAMERAS:
        frame = world.render(camera)
        assert frame.shape == (240, 320, 3) and frame.dtype == np.uint8
        assert frame.std() > 10
    assert world.render("broadcast", 640, 480).shape == (480, 640, 3)


def test_overlay_markers_show_in_renders(world):
    world.place((-0.5, 0.0, 0.0), (0.4, 0.3))
    plain = world.render("overhead").astype(int)
    plan = np.array([[-0.5 + 0.06 * (index + 1), 0.02 * index, 0.0] for index in range(8)])
    world.set_overlay([plan, plan + [0.0, 0.15, 0.0]])
    marked = world.render("overhead").astype(int)
    unmarked = world.render("overhead", overlay=False).astype(int)
    world.set_overlay(None)
    assert (np.abs(marked - plain).sum(axis=2) > 60).sum() > 100
    np.testing.assert_array_equal(unmarked, plain)


def test_aruco_tags_read_where_they_are_and_which_way_they_face(world):
    robot, defender = (-0.4, 0.2, 0.7), (0.5, -0.1, -2.0)
    world.place(robot, (0.0, -0.4), defender=defender)
    width, height = 960, 720
    tags = detect_tags(world.render("overhead", width, height))
    assert sorted(tags) == sorted([*CORNER_TAG_IDS, ROBOT_TAG_ID, DEFENDER_TAG_ID])
    for tag_id, (x, y) in zip(CORNER_TAG_IDS, CORNER_TAG_POSITIONS):
        assert np.hypot(*(tags[tag_id][0] - overhead_pixel(x, y, 0.001, width, height))) < 1.5
    for tag_id, (x, y, heading) in ((ROBOT_TAG_ID, robot), (DEFENDER_TAG_ID, defender)):
        center, tag_heading = tags[tag_id]
        assert np.hypot(*(center - overhead_pixel(x, y, ROBOT_TAG_HEIGHT, width, height))) < 1.5
        assert abs(wrap_angle(tag_heading - heading)) < np.radians(3)


def test_chase_camera_follows_the_robot_smoothly(world):
    world.place((0.0, 0.0, 0.0), (0.6, 0.5))
    assert abs(world.chase.azimuth - CHASE_SIDE_ANGLE) < 1e-6
    azimuths = []
    for _ in range(40):
        world.step(0.0, 1.5)
        azimuths.append(world.chase.azimuth)
    steps = np.diff(azimuths)
    assert np.all(steps > 0) and steps.max() < 10
    heading = np.degrees(world.state().robot[2]) + CHASE_SIDE_ANGLE
    for _ in range(40):
        world.step(0.0, 0.0)
    assert abs((world.chase.azimuth - heading + 180) % 360 - 180) < 1.0
