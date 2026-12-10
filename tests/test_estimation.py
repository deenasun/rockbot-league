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


def test_ball_last_seen_against_the_side_is_carried_dead_ahead():
    import math

    from rockbot_core.estimation import Estimator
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
    assert abs(forward - (ROBOT_RADIUS + BALL_RADIUS)) < 1e-6 and abs(sideways) < 1e-6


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


def test_carried_ball_in_plain_view_but_unseen_is_lost():
    from rockbot_core.estimation import LOST_AFTER, Estimator, hidden_by_robot
    from rockbot_core.types import Limits, Pose2D

    camera = (0.0, 2.0, 1.2)  # off the near long side, looking across the field
    robot = Pose2D(0.0, 0.0, 0.0)
    # the robot hides the floor just behind it from this camera, but not its front
    assert hidden_by_robot(camera, robot, (0.0, -0.17), 0.21)
    assert not hidden_by_robot(camera, robot, (0.155, 0.0), 0.21)

    est = Estimator(Limits(ball_prediction_timeout=5.0))
    goal = ((1.0, -0.2), (1.0, 0.2))
    est.observe(0.0, robot=robot, ball=(0.155, 0.0), goal=goal)
    stamp = 0.0
    for k in range(LOST_AFTER):
        stamp = 0.5 + 0.25 * k
        for j in range(5):
            est.update_odometry(stamp - 0.2 + 0.05 * j, 0.0, 0.0)
        est.observe(stamp, robot=robot)
        assert abs(est.predict(stamp).ball[0] - 0.155) < 1e-6  # still carried until the last miss
        est.ball_missing(stamp, camera, 0.21)
    assert est.guide_offset is None


def test_carried_ball_behind_the_robot_from_the_camera_stays_carried():
    from rockbot_core.estimation import LOST_AFTER, Estimator
    from rockbot_core.types import Limits, Pose2D

    camera = (0.0, 2.0, 1.2)
    robot = Pose2D(0.0, 0.0, -1.5708)  # facing away from the camera, so the guide is in the robot's shadow
    est = Estimator(Limits(ball_prediction_timeout=5.0))
    est.observe(0.0, robot=robot, ball=(0.0, -0.155), goal=((1.0, -0.2), (1.0, 0.2)))
    for k in range(LOST_AFTER + 2):
        stamp = 0.5 + 0.25 * k
        for j in range(5):
            est.update_odometry(stamp - 0.2 + 0.05 * j, 0.0, 0.0)
        est.observe(stamp, robot=robot)
        est.ball_missing(stamp, camera, 0.21)
    assert est.guide_offset is not None


def test_a_wobbling_tag_is_smoothed_and_a_glitch_is_dropped():
    from rockbot_core.estimation import RELOCK_AFTER, Estimator

    est = Estimator(Limits(ball_prediction_timeout=5.0))
    est.observe(0.0, robot=Pose2D(0.0, 0.0, 0.0), ball=(0.5, 0.0), goal=((1.0, -0.2), (1.0, 0.2)))
    t = 0.0
    for k in range(1, 6):  # standing still, the tag's heading wobbles 0.1 rad either way
        t = 0.05 * k
        est.update_odometry(t, 0.0, 0.0)
        est.observe(t, robot=Pose2D(0.0, 0.0, 0.1 if k % 2 else -0.1), ball=(0.5, 0.0))
    assert abs(est.predict(t).robot.theta) < 0.06
    # one frame far off is a glitch: the estimate stays put
    est.update_odometry(t + 0.05, 0.0, 0.0)
    est.observe(t + 0.05, robot=Pose2D(0.4, 0.0, 0.0))
    assert est.predict(t + 0.05).robot.x < 0.05
    # but several agreeing frames mean the robot really is there
    for k in range(2, RELOCK_AFTER + 1):
        est.update_odometry(t + 0.05 * k, 0.0, 0.0)
        est.observe(t + 0.05 * k, robot=Pose2D(0.4, 0.0, 0.0))
    assert est.predict(t + 0.05 * RELOCK_AFTER).robot.x == 0.4


def test_a_tag_heading_off_the_direction_of_travel_is_measured():
    import math as m

    from rockbot_core.estimation import Estimator

    est = Estimator(Limits(ball_prediction_timeout=5.0))
    est.observe(0.0, robot=Pose2D(0.0, 0.0, 0.0), ball=(0.5, 0.0), goal=((1.0, -0.2), (1.0, 0.2)))
    # the robot drives along +x at 0.15 m/s, but its tag reports a heading 0.4 rad to the left
    for k in range(1, 30):
        t = 0.05 * k
        est.update_odometry(t, 0.15, 0.0)
        est.observe(t, robot=Pose2D(0.15 * t, 0.0, 0.4))
    assert est.heading_error is not None and abs(est.heading_error + 0.4) < 0.05
