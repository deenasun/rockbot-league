import math

import cv2
import front_images
import numpy as np
import pytest

from rockbot_core.config import load_config
from rockbot_core.front_camera import DEFAULTS, FrontCamera
from rockbot_core.perception import Tracker

PICKLEBALL = 0.037  # meters; the lab's purple ball
PURPLE = (160, 40, 120)  # BGR, hue 140 in OpenCV's scale
CONFIG = {"ball": {"lower": [125, 60, 40], "upper": [160, 255, 255], "min_area": 30.0, "radius": PICKLEBALL}}


def render(camera, size, forward, left, height=PICKLEBALL, radius=PICKLEBALL, color=PURPLE, image=None):
    return front_images.render(camera, size, forward, left, height, radius, color, image)


@pytest.mark.parametrize(
    "forward, left",
    [(0.15, 0.0), (0.2, 0.05), (0.25, -0.1), (0.3, 0.15), (0.5, 0.0), (0.5, 0.25), (0.8, -0.3), (1.2, 0.2)],
)
def test_a_drawn_ball_is_found_where_it_was_drawn(forward, left):
    camera = FrontCamera(CONFIG)
    ball = camera.detect(render(camera, (320, 180), forward, left))
    assert ball is not None
    # within 2% of the distance, and a tenth of a degree of bearing from the lens
    assert math.hypot(ball.forward - forward, ball.left - left) < 0.02 * math.hypot(forward, left)
    lens = camera.position
    assert math.degrees(abs(math.atan2(ball.left - lens[1], ball.forward - lens[0]) - math.atan2(left - lens[1], forward - lens[0]))) < 0.1


def test_a_ball_in_the_v_runs_off_the_frame_and_is_still_placed_in_the_v():
    camera = FrontCamera(CONFIG)
    ball = camera.detect(render(camera, (320, 180), 0.142, 0.01))  # touching the robot's front, a little left
    assert ball is not None and ball.clipped
    assert ball.forward == pytest.approx(0.142, abs=0.003) and ball.left == pytest.approx(0.01, abs=0.003)


def test_a_ball_filling_the_whole_frame_is_against_the_lens():
    camera = FrontCamera(CONFIG)
    image = np.full((180, 320, 3), PURPLE, np.uint8)
    ball = camera.detect(image)
    assert ball is not None and ball.clipped
    assert abs(ball.left) < 1e-6 and ball.forward < camera.position[0] + 0.12


def test_a_tilted_and_turned_camera_is_undone():
    config = {**CONFIG, "front_camera": {"position": [0.05, 0.02, 0.12], "pitch": 20.0, "yaw": 10.0, "horizontal_fov": 60.0}}
    camera = FrontCamera(config)
    for forward, left in [(0.25, 0.0), (0.4, 0.15), (0.6, -0.1)]:
        ball = camera.detect(render(camera, (320, 240), forward, left))
        assert (ball.forward, ball.left) == pytest.approx((forward, left), abs=0.01)


def test_a_calibrated_matrix_and_lens_distortion_are_used():
    k = np.array([[300.0, 0, 170], [0, 300.0, 85], [0, 0, 1]])
    distortion = np.array([-0.2, 0.05, 0, 0, 0])
    camera = FrontCamera({**CONFIG, "front_camera": {"matrix": k.tolist(), "image_size": [320, 180], "distortion": distortion.tolist()}})
    plain = FrontCamera({**CONFIG, "front_camera": {"matrix": k.tolist(), "image_size": [320, 180]}})
    image = render(plain, (320, 180), 0.4, 0.12)
    # move every pixel to where a lens with this distortion would put it
    u, v = np.meshgrid(np.arange(320, dtype=np.float32), np.arange(180, dtype=np.float32))
    ideal = cv2.undistortPoints(np.stack([u.ravel(), v.ravel()], -1).reshape(-1, 1, 2), k, distortion, P=k).reshape(180, 320, 2)
    distorted = cv2.remap(image, ideal[..., 0], ideal[..., 1], cv2.INTER_NEAREST)
    ball = camera.detect(distorted)
    assert (ball.forward, ball.left) == pytest.approx((0.4, 0.12), abs=0.01)
    # the same image read with the image size halved: the matrix scales with it
    small = cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA)
    assert plain.detect(small).left == pytest.approx(0.12, abs=0.015)


def test_specks_strips_raised_blobs_and_two_balls_are_not_the_ball():
    camera = FrontCamera(CONFIG)
    speck = np.full((180, 320, 3), (90, 110, 90), np.uint8)
    cv2.circle(speck, (160, 90), 2, PURPLE, -1)
    assert camera.detect(speck) is None
    strip = np.full((180, 320, 3), (90, 110, 90), np.uint8)
    cv2.rectangle(strip, (100, 80), (220, 92), PURPLE, -1)
    assert camera.detect(strip) is None
    assert "not round" in camera.examine(strip)[0].reason
    raised = render(camera, (320, 180), 0.8, 0.0, height=0.2)  # something purple on a bag or a sleeve, well off the floor
    assert camera.detect(raised) is None
    assert camera.examine(raised)[0].reason == "not on the floor"
    two = render(camera, (320, 180), 0.5, 0.2, image=render(camera, (320, 180), 0.5, -0.2))
    assert camera.detect(two) is None


def test_the_ball_block_and_the_defaults_make_a_camera_without_a_front_camera_block():
    camera = FrontCamera(load_config("config/field.yaml"))
    assert camera.matrix is None and camera.intrinsics(320, 180)[0, 0] == pytest.approx(160 / math.tan(math.radians(35)))
    assert FrontCamera(CONFIG).position.tolist() == DEFAULTS["position"]
    with pytest.raises(ValueError):
        FrontCamera({**CONFIG, "front_camera": {"horizontal_fov": 0}})


def test_the_tracker_feeds_front_frames_to_its_estimator():
    from rockbot_core.types import Pose2D

    tracker = Tracker(load_config("config/field.yaml"))
    tracker.estimator.observe(10.0, robot=Pose2D(0.0, 0.0, 0.0), ball=(0.5, 0.0), goal=((1, -0.2), (1, 0.2)))
    image = render(tracker.front or FrontCamera(tracker.cfg), (320, 180), 0.3, 0.05, height=0.05, radius=0.05, color=(0, 110, 255))
    ball = tracker.update_front(image, 10.05)
    assert ball is not None and (ball.forward, ball.left) == pytest.approx((0.3, 0.05), abs=0.01)
    state = tracker.predict(10.05)
    assert state.front_stamp == 10.05 and state.ball == pytest.approx((0.3, 0.05), abs=0.01)


def onboard_world():
    pytest.importorskip("mujoco")
    from rockbot_core.sim.world import World

    return World(cameras=("onboard",))


def truth_relative(world):
    truth = world.state()
    x, y, heading = truth.robot
    dx, dy = truth.ball[0] - x, truth.ball[1] - y
    return math.cos(heading) * dx + math.sin(heading) * dy, -math.sin(heading) * dx + math.cos(heading) * dy


def sim_cases(world, camera, size, cases):
    """Distance and bearing errors, seen from the lens, for balls placed at (forward, left) from a robot at (-0.5, 0) facing the goal."""
    errors = []
    lens = camera.position
    for forward, left in cases:
        world.place((-0.5, 0.0, 0.0), (-0.5 + forward, left))
        true_forward, true_left = truth_relative(world)
        image = cv2.cvtColor(world.render("onboard", *size, overlay=False), cv2.COLOR_RGB2BGR)
        ball = camera.detect(image)
        assert ball is not None, (forward, left, [c.reason for c in camera.examine(image)])
        distance = math.hypot(true_forward - lens[0], true_left - lens[1])
        seen = math.hypot(ball.forward - lens[0], ball.left - lens[1])
        bearing = math.atan2(ball.left - lens[1], ball.forward - lens[0]) - math.atan2(true_left - lens[1], true_forward - lens[0])
        errors.append((distance, seen - distance, math.degrees(bearing)))
    return errors


SIM_CASES = [(0.16, 0.0), (0.2, 0.06), (0.25, -0.08), (0.3, 0.12), (0.4, -0.15), (0.5, 0.0), (0.5, 0.2), (0.7, -0.2), (1.0, 0.0), (1.2, 0.3)]


def test_the_sim_onboard_camera_finds_the_ball_where_it_is():
    from rockbot_core.sim import model

    world = onboard_world()
    f = 120 / math.tan(math.radians(model.CAMERA_FOVY) / 2)
    config = load_config("config/field.yaml")
    config["front_camera"] = {"matrix": [[f, 0, 159.5], [0, f, 119.5], [0, 0, 1]], "image_size": [320, 240],
                              "position": list(model.CAMERA_POSITION), "pitch": math.degrees(model.CAMERA_TILT)}
    for distance, error, bearing in sim_cases(world, FrontCamera(config), (320, 240), SIM_CASES):
        assert abs(error) < 0.01 + 0.01 * distance and abs(bearing) < 0.5


def test_the_sim_onboard_camera_moved_low_and_level_like_lemons_finds_the_ball():
    import mujoco

    world = onboard_world()
    camera_id = world.model.camera("onboard").id
    axes = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)  # columns: the camera's right, up and backward in the robot's frame
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, axes.ravel())
    world.model.cam_pos[camera_id] = (0.06, 0.0, 0.03)
    world.model.cam_quat[camera_id] = quaternion
    world.model.cam_fovy[camera_id] = 2 * math.degrees(math.atan(math.tan(math.radians(35)) * 180 / 320))
    config = load_config("config/field.yaml")
    config["front_camera"] = {"horizontal_fov": 70.0, "position": [0.06, 0.0, 0.03]}
    for distance, error, bearing in sim_cases(world, FrontCamera(config), (320, 180), SIM_CASES):
        assert abs(error) < 0.01 + 0.01 * distance and abs(bearing) < 0.5
