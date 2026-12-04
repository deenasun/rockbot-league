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
