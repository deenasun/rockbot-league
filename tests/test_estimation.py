import math

import pytest

from rockbot_core.types import Limits, Pose2D


def estimator():
    from rockbot_core.estimation import Estimator

    e = Estimator(Limits())
    e.observe(10.0, robot=Pose2D(-0.4, 0, 0), ball=(0, 0), goal=((1, -0.2), (1, 0.2)))
    return e


def test_odometry_and_imu_bridge_robot_but_preserve_visual_age():
    e = estimator()
    assert e.update_odometry(10.0, 0.1, 0)
    assert e.update_imu(10.0, 1.0)
    s = e.predict(10.2)
    assert s.valid
    assert s.robot.x == pytest.approx(-0.4 + 0.1 * math.sin(0.2))
    assert s.robot.theta == pytest.approx(0.2)
    assert s.robot_observed_stamp == s.ball_observed_stamp == 10
    assert not e.predict(10.41).valid


def test_fresh_robot_does_not_refresh_missing_ball():
    e = estimator()
    e.observe(10.5, robot=Pose2D(-0.3, 0, 0))
    assert not e.predict(10.5).valid
    assert e.predict(10.5).ball_observed_stamp == 10


def test_ball_and_robot_observations_are_independent():
    e = estimator()
    e.update_odometry(10, 0.1, 0)
    e.observe(10.2, ball=(0.02, 0))
    s = e.predict(10.2)
    assert s.valid and s.ball == pytest.approx((0.02, 0))
    assert s.robot.x == pytest.approx(-0.38)
    assert s.ball_velocity[0] > 0
    assert s.robot_observed_stamp == 10


def test_support_samples_must_increase_and_be_finite():
    e = estimator()
    assert e.update_odometry(10, 0.1, 0)
    assert not e.update_odometry(9.9, 0.2, 0)
    assert not e.update_imu(10, float("nan"))
    assert not e.predict(10.2).valid
    assert e.update_odometry(10.21, 0.1, 0)
    assert e.predict(10.21).valid


def test_prediction_needs_recent_motion_support_and_reset_needs_observations():
    e = estimator()
    assert not e.predict(10.1).valid
    e.update_odometry(10, 0.1, 0)
    assert not e.predict(10.31).valid
    e.reset()
    assert not e.predict(10.32).valid


def test_ball_hidden_in_the_guide_rides_with_the_robot():
    from rockbot_core.estimation import Estimator
    from rockbot_core.types import Limits, Pose2D

    est = Estimator(Limits(ball_prediction_timeout=5.0))
    goal = ((1.0, -0.2), (1.0, 0.2))
    est.observe(0.0, robot=Pose2D(0.0, 0.0, 0.0), ball=(0.155, 0.0), goal=goal)
    for k in range(1, 21):
        est.update_odometry(k * 0.05, 0.1, 0.0)
    est.observe(1.0, robot=Pose2D(0.1, 0.0, 0.0))
    state = est.predict(1.0)
    assert state.valid
    assert abs(state.ball[0] - 0.255) < 1e-6 and abs(state.ball[1]) < 1e-6
    assert abs(state.ball_velocity[0] - 0.1) < 1e-6


def test_ball_last_seen_against_the_side_is_carried_in_front():
    import math

    from rockbot_core.estimation import GUIDE_ANGLE, Estimator
    from rockbot_core.field import BALL_RADIUS, ROBOT_RADIUS
    from rockbot_core.types import Limits, Pose2D

    est = Estimator(Limits(ball_prediction_timeout=5.0))
    goal = ((1.0, -0.2), (1.0, 0.2))
    # the lab reading on Dec 6: a sliver of ball 1 cm behind the axle and 7 cm to the right
    est.observe(0.0, robot=Pose2D(0.585, 0.088, -0.02), ball=(0.574, 0.017), goal=goal)
    for k in range(1, 11):
        est.update_odometry(k * 0.05, 0.0, 0.0)
    est.observe(0.5, robot=Pose2D(0.585, 0.088, -0.02))
    ball = est.predict(0.5).ball
    dx, dy = ball[0] - 0.585, ball[1] - 0.088
    c, s = math.cos(-0.02), math.sin(-0.02)
    forward, sideways = c * dx + s * dy, -s * dx + c * dy
    assert abs(math.hypot(forward, sideways) - (ROBOT_RADIUS + BALL_RADIUS)) < 1e-6
    assert abs(math.atan2(sideways, forward) + GUIDE_ANGLE) < 1e-6


def test_ball_far_from_the_robot_is_not_carried():
    from rockbot_core.estimation import Estimator
    from rockbot_core.types import Limits, Pose2D

    est = Estimator(Limits(ball_prediction_timeout=5.0))
    goal = ((1.0, -0.2), (1.0, 0.2))
    est.observe(0.0, robot=Pose2D(0.0, 0.0, 0.0), ball=(0.5, 0.0), goal=goal)
    for k in range(1, 11):
        est.update_odometry(k * 0.05, 0.1, 0.0)
    est.observe(0.5, robot=Pose2D(0.05, 0.0, 0.0))
    assert abs(est.predict(0.5).ball[0] - 0.5) < 1e-6


def test_free_ball_stops_extrapolating():
    from rockbot_core.estimation import Estimator
    from rockbot_core.types import Limits, Pose2D

    est = Estimator(Limits(ball_prediction_timeout=5.0))
    goal = ((1.0, -0.2), (1.0, 0.2))
    est.observe(0.0, robot=Pose2D(-0.5, 0.0, 0.0), ball=(0.0, 0.0), goal=goal)
    est.observe(0.1, robot=Pose2D(-0.5, 0.0, 0.0), ball=(0.01, 0.0))
    far = est.predict(3.0).ball[0]
    assert far < 0.01 + 0.4 * 0.2 + 1e-9
