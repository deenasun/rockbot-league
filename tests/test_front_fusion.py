"""The front camera in the estimator: fusion close in, the guide carry and the hidden ball."""

import math

import numpy as np
import pytest

from rockbot_core.estimation import CARRY_AFTER, FRONT_MISSES, Estimator
from rockbot_core.field import BALL_RADIUS, ROBOT_RADIUS
from rockbot_core.types import Limits, Pose2D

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

