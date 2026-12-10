"""The front camera in the estimator (fusion close in, the guide carry, the hidden ball) and in the flow planner (a slip out of the V caught against the push model's expectation)."""

import math

import numpy as np
import pytest

from rockbot_core.estimation import CARRY_AFTER, FRONT_MISSES, Estimator
from rockbot_core.field import BALL_RADIUS, ROBOT_RADIUS
from rockbot_core.types import Limits, Pose2D, State

GOAL = ((1.0, -0.2), (1.0, 0.2))
CONTACT = ROBOT_RADIUS + BALL_RADIUS
LAB = Limits(ball_prediction_timeout=8.0, robot_prediction_timeout=2.0)  # docs/lab-runbook.md, one-time setup step 2
CAMERA = (-2.0, 0.0, 2.25)  # the overhead camera, placed so the robot driving toward +x hides a ball in its V


def started(limits=Limits(), ball=(CONTACT, 0.0)):
    e = Estimator(limits)
    e.update_odometry(10.0, 0.0, 0.0)
    e.observe(10.0, robot=Pose2D(0.0, 0.0, 0.0), ball=ball, goal=GOAL)
    return e


def test_a_close_front_sighting_sets_the_ball_relative_to_the_robot_over_the_overhead_estimate():
    e = started()
    e.update_odometry(10.03, 0.0, 0.0)
    e.observe_front(10.03, (0.16, 0.05))  # riding the left corner of the V, where the overhead camera puts it in the middle
    assert e.predict(10.03).ball == pytest.approx((0.16, 0.05))
    e.update_odometry(10.05, 0.0, 0.0)
    e.observe(10.05, robot=Pose2D(0.0, 0.0, 0.0), ball=(CONTACT, 0.0))
    s = e.predict(10.05)
    assert s.ball == pytest.approx((0.16, 0.05)) and s.ball_observed_stamp == 10.03
    assert s.front_stamp == 10.03 and s.front_ball == pytest.approx((0.16, 0.05))


def test_the_sighting_goes_through_the_robots_pose_into_the_field():
    e = Estimator(Limits())
    e.update_odometry(10.0, 0.0, 0.0)
    e.observe(10.0, robot=Pose2D(0.2, -0.1, math.pi / 2), ball=(0.0, 0.0), goal=GOAL)
    e.observe_front(10.02, (0.3, -0.1))
    assert e.predict(10.02).ball == pytest.approx((0.3, 0.2))


def test_a_far_front_sighting_leaves_the_ball_to_the_overhead_camera():
    e = started(ball=(0.8, 0.0))
    e.observe_front(10.03, (0.85, 0.1))
    s = e.predict(10.03)
    assert s.ball == pytest.approx((0.8, 0.0)) and s.ball_observed_stamp == 10.0
    assert s.front_ball == pytest.approx((0.85, 0.1))
    e.observe(10.05, robot=Pose2D(0.0, 0.0, 0.0), ball=(0.79, 0.0))
    assert e.predict(10.05).ball == pytest.approx((0.79, 0.0))


def test_a_ball_hidden_from_the_overhead_camera_stays_seen_through_the_front_camera():
    with_front, without = started(), started()
    for k in range(1, 16):
        t = 10.0 + k / 15
        for e in (with_front, without):
            e.update_odometry(t, 0.0, 0.0)
            e.observe(t, robot=Pose2D(0.0, 0.0, 0.0))  # the robot is seen, the ball behind it is not
        with_front.observe_front(t, (CONTACT, 0.02))
    assert with_front.predict(11.0).valid and with_front.predict(11.0).ball_observed_stamp == pytest.approx(11.0)
    assert not without.predict(11.0).valid  # past the 0.4 s ball timeout


def drive(e, start, end, speed, front=None):
    """Drive straight ahead at `speed`, the robot seen and the ball hidden; `front(t)` gives the front camera's sighting, if it runs."""
    t = start
    while t < end - 1e-9:
        t = round(t + 1 / 15, 6)
        e.update_odometry(t, speed, 0.0)
        e.observe(t, robot=Pose2D(speed * (t - 10.0), 0.0, 0.0))
        e.ball_missing(t, CAMERA, 0.21)
        if front is not None:
            e.observe_front(t, front(t))
    return t


def test_a_carried_ball_the_front_camera_no_longer_sees_is_not_carried():
    with_front, without = started(LAB), started(LAB)
    with_front.observe_front(10.0, (CONTACT, 0.0))
    drive(without, 10.0, 11.2, 0.1)
    drive(with_front, 10.0, 11.2, 0.1, front=lambda t: (CONTACT, 0.0) if t < 10.2 else None)
    carried, dropped = without.predict(11.2), with_front.predict(11.2)
    assert carried.ball[0] == pytest.approx(0.12 + CONTACT, abs=0.01)  # dead ahead of the robot, which drove 12 cm
    # where the front camera last saw it, moved on at its last velocity for at most 0.4 s, then left there
    assert dropped.ball[0] < 0.02 + CONTACT + 0.04 and dropped.ball == with_front.predict(10.8).ball
    assert dropped.front_ball is None and with_front.guide_offset is None


def test_one_blurred_frame_is_not_a_slip():
    e = started(LAB)
    e.observe_front(10.0, (CONTACT, 0.0))
    e.update_odometry(10.07, 0.0, 0.0)
    e.observe_front(10.07, None)
    assert FRONT_MISSES > 1 and e.predict(10.07).front_ball == pytest.approx((CONTACT, 0.0))


def test_a_ball_seen_outside_the_vs_mouth_is_placed_there_and_never_carried():
    e = started(LAB)
    e.update_odometry(10.07, 0.0, 0.0)
    e.observe_front(10.07, (0.12, 0.13))  # 47 degrees left, against the outside of the wing
    assert e.predict(10.07).ball == pytest.approx((0.12, 0.13))
    assert e.guide_offset is None
    assert e.predict(10.07 + CARRY_AFTER + 0.2).ball == pytest.approx((0.12, 0.13))


def test_switching_cameras_does_not_read_as_ball_motion():
    e = started(ball=(0.3, 0.0))
    e.update_odometry(10.05, 0.0, 0.0)
    e.observe(10.05, robot=Pose2D(0.0, 0.0, 0.0), ball=(0.3, 0.0))
    e.observe_front(10.07, (0.3, 0.03))  # the front camera puts it 3 cm left of where the overhead camera does
    assert np.linalg.norm(e.predict(10.07).ball_velocity) < 0.01
    e.observe_front(10.14, (0.3, 0.03))
    assert np.linalg.norm(e.predict(10.14).ball_velocity) < 0.01


def test_a_lone_jump_waits_for_a_second_sighting_that_agrees():
    e = started(ball=(0.3, 0.0))
    e.observe_front(10.03, (0.3, 0.0))
    e.observe_front(10.1, (0.3, 0.25))
    assert e.predict(10.1).ball == pytest.approx((0.3, 0.0))
    e.observe_front(10.17, (0.3, 0.24))
    assert e.predict(10.17).ball == pytest.approx((0.3, 0.24))


def test_without_front_frames_the_state_carries_no_front_data():
    e = started(LAB)
    drive(e, 10.0, 10.6, 0.1)
    s = e.predict(10.6)
    assert s.front_stamp is None and s.front_ball is None
    assert s.ball[0] == pytest.approx(0.06 + CONTACT, abs=0.01)  # the carry rule as before


# The flow planner, with candidate plans replaced by a straight push so only the front-camera check is under test.

torch_needed = pytest.mark.skipif(__import__("importlib").util.find_spec("torch") is None, reason="needs torch")


def flow_planner(tmp_path, monkeypatch):
    import torch

    from rockbot_core.learning.data import Normalizer
    from rockbot_core.learning.features import ACTION_NAMES, STATE_NAMES
    from rockbot_core.learning.flow import FlowPlanner
    from rockbot_core.learning.model import build_policy

    model = build_policy("flow", state_dim=12, action_dim=4, chunk_size=8, hidden_dims=(16, 16), time_dim=8)
    norm = Normalizer(np.zeros(12), np.ones(12), np.zeros((8, 4)), np.ones((8, 4)))
    torch.save({"model": model.state_dict(), "policy_type": "flow", "state_dim": 12, "action_dim": 4, "chunk_size": 8, "hidden_dims": [16, 16],
                "time_dim": 8, "normalizer": norm.to_dict(), "relative_waypoints": True, "state_names": STATE_NAMES, "action_names": ACTION_NAMES,
                "flow_num_steps": 2, "step": 0, "config": {}}, tmp_path / "placeholder.pt")
    planner = FlowPlanner(tmp_path / "placeholder.pt", LAB, steps=2, realign=True, governor=True)

    def straight(state):
        r = state.robot
        return np.array([[[r.x + 0.12 * 0.25 * k * math.cos(r.theta), r.y + 0.12 * 0.25 * k * math.sin(r.theta), r.theta] for k in range(1, 9)]])

    monkeypatch.setattr(planner, "_sample_candidates", straight)
    return planner


def state(t, robot, ball, front=None, front_stamp=None):
    return State(t, robot, ball, (0.0, 0.0), GOAL, robot_velocity=(0.12, 0.0), front_stamp=front_stamp, front_ball=front)


def ahead(robot, forward, left):
    c, s = math.cos(robot.theta), math.sin(robot.theta)
    return (robot.x + c * forward - s * left, robot.y + s * forward + c * left)


@torch_needed
def test_a_ball_seen_past_the_vs_mouth_where_the_plan_expected_it_in_the_v_is_a_slip(tmp_path, monkeypatch):
    planner = flow_planner(tmp_path, monkeypatch)
    robot = Pose2D(-0.3, 0.0, 0.0)
    assert planner.plan(state(10.0, robot, ahead(robot, CONTACT, 0.0), (CONTACT, 0.0), 10.0)).planner == "flow"
    robot = Pose2D(-0.276, 0.0, 0.0)
    corner = (0.14, 0.09)  # 33 degrees left: past the V's mouth, not yet beside the robot where the old rule looks
    plan = planner.plan(state(10.2, robot, ahead(robot, *corner), corner, 10.18))
    assert plan.planner == "realign:slip"
    assert planner.front_note == "expected the ball in the V, seen 33 deg left at 0.17 m"
    assert plan.poses[-1].x < robot.x  # it reverses
    # it keeps realigning for the full move, still named for the slip
    assert planner.plan(state(10.4, plan.poses[0], ahead(robot, *corner), None, 10.38)).planner == "realign:slip"


@torch_needed
def test_a_ball_the_front_camera_cannot_see_where_the_plan_expected_it_in_the_v_is_a_slip(tmp_path, monkeypatch):
    planner = flow_planner(tmp_path, monkeypatch)
    robot = Pose2D(-0.3, 0.0, 0.0)
    planner.plan(state(10.0, robot, ahead(robot, CONTACT, 0.0), (CONTACT, 0.0), 10.0))
    beside = ahead(robot, 0.05, 0.19)  # where the estimator left it: its last sighting, at the edge of the view
    plan = planner.plan(state(10.2, robot, beside, None, 10.18))
    assert plan.planner == "realign:slip" and planner.front_note == "expected the ball in the V, not in view"


@torch_needed
def test_without_the_front_camera_the_same_slip_goes_unnoticed_as_before(tmp_path, monkeypatch):
    planner = flow_planner(tmp_path, monkeypatch)
    robot = Pose2D(-0.3, 0.0, 0.0)
    planner.plan(state(10.0, robot, ahead(robot, CONTACT, 0.0)))
    robot = Pose2D(-0.276, 0.0, 0.0)
    assert planner.plan(state(10.2, robot, ahead(robot, 0.14, 0.09))).planner == "flow"
    assert planner.front_note == ""
    # a stale front frame counts as no front camera
    planner.plan(state(10.4, robot, ahead(robot, CONTACT, 0.0), (CONTACT, 0.0), 10.4))
    assert planner.plan(state(10.6, robot, ahead(robot, 0.14, 0.09), None, 10.2)).planner == "flow"


@torch_needed
def test_a_ball_rolled_ahead_or_still_in_the_v_is_no_surprise_and_a_held_ball_is_noted(tmp_path, monkeypatch):
    planner = flow_planner(tmp_path, monkeypatch)
    robot = Pose2D(-0.3, 0.0, 0.0)
    planner.plan(state(10.0, robot, ahead(robot, CONTACT, 0.0), (CONTACT, 0.0), 10.0))
    assert planner.plan(state(10.2, robot, ahead(robot, 0.3, 0.05), (0.3, 0.05), 10.2)).planner == "flow"  # rolled ahead
    assert planner.front_note == ""
    planner.plan(state(10.4, robot, ahead(robot, 0.5, 0.0), (0.5, 0.0), 10.4))  # free, half a meter ahead
    plan = planner.plan(state(10.6, robot, ahead(robot, CONTACT, 0.01), (CONTACT, 0.01), 10.6))
    assert plan.planner == "flow" and planner.front_note == "expected the ball free, seen in the V"


@torch_needed
def test_a_ball_sliding_off_the_vs_corner_mid_push_starts_realign_within_a_few_frames(tmp_path, monkeypatch):
    """The detector, estimator and planner together, as on the robot: the overhead camera loses the ball behind the robot while it pushes, then the ball slides off the V's left corner.

    The front camera's frames are drawn from the ball's true position with the default mounting, so the ball leaves its view the way it would.
    """
    from front_images import render

    from rockbot_core.config import load_config
    from rockbot_core.front_camera import FrontCamera

    camera = FrontCamera(load_config("config/field.yaml"))

    def run(front_camera):
        planner = flow_planner(tmp_path, monkeypatch)
        t, robot = 10.0, Pose2D(-0.3, 0.0, 0.0)
        e = Estimator(LAB)
        e.update_odometry(t, 0.12, 0.0)
        e.observe(t, robot=robot, ball=ahead(robot, CONTACT, 0.0), goal=GOAL)
        names, crossed, last_seen = [], None, None
        for k in range(1, 46):  # 3 s of 15 fps frames
            t = round(10.0 + k / 15, 6)
            robot = Pose2D(-0.3 + 0.12 * (t - 10.0), 0.0, 0.0)
            angle = 0.0 if t < 11.0 else min(math.radians(70), math.radians(60) * (t - 11.0))  # slides off from t = 11 s at 60 degrees a second
            e.update_odometry(t, 0.12, 0.0)
            e.observe(t, robot=robot)  # the ball is hidden behind the robot
            e.ball_missing(t, CAMERA, 0.21)
            if front_camera:
                image = render(camera, (320, 180), CONTACT * math.cos(angle), CONTACT * math.sin(angle), BALL_RADIUS, BALL_RADIUS, (0, 110, 255))
                ball = camera.detect(image)
                e.observe_front(t, None if ball is None else (ball.forward, ball.left))
                last_seen = math.degrees(angle) if ball is not None else last_seen
            if crossed is None and angle > math.radians(30):
                crossed = t
            if k % 3 == 0:  # replan every 0.2 s
                names.append((t, planner.plan(e.predict(t)).planner))
        return names, crossed, last_seen

    names, crossed, last_seen = run(front_camera=True)
    first = next(t for t, name in names if name == "realign:slip")
    assert first - crossed <= 0.4  # within two replans, six frames, of the ball passing the V's mouth
    assert 20 < last_seen < 35  # the camera in the V loses a ball touching the robot's front about where the mouth is
    assert all(name == "flow" for t, name in names if t < 11.0)  # no slip while the ball rides in the middle of the V
    names, _, _ = run(front_camera=False)
    assert all(name == "flow" for _, name in names)  # the estimator carries the hidden ball dead ahead, as it always did
