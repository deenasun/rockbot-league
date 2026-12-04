import math
from dataclasses import replace

import numpy as np
import pytest

from rockbot_core.control import Navigator, sample_trajectory, validate_trajectory
from rockbot_core.evaluation import goal_crossed
from rockbot_core.types import Limits, Pose2D, Scan, State, Trajectory

GOAL = ((1.0, -0.2), (1.0, 0.2))


def scene(stamp=10.0):
    return State(stamp, Pose2D(-0.4, 0.0, 0.0), (0.0, 0.0), (0.0, 0.0), GOAL)


def straight(state, distance):
    start = state.robot
    poses = tuple(replace(start, x=start.x + i * distance) for i in range(1, 9))
    return Trajectory(state.stamp, start, poses)


def test_field_bounds_are_centered_on_robot_coordinates():
    limits = Limits()
    assert limits.contains(Pose2D(-0.80, -0.55, 0.0))
    assert not limits.contains(Pose2D(-0.95, -0.55, 0.0))
    assert not limits.contains(Pose2D(0.0, 0.68, 0.0))


def test_observed_goal_opens_only_between_its_posts():
    limits = Limits()
    goal = ((1.0, 0.1), (1.0, 0.5))
    assert limits.contains(Pose2D(1.005, 0.3, 0.0), goal)
    assert not limits.contains(Pose2D(0.95, 0.45, 0.0), goal)
    assert not limits.contains(Pose2D(0.95, 0.0, 0.0), goal)
    assert not limits.contains(Pose2D(1.10, 0.3, 0.0), goal)


def test_reverse_plan_tracks_with_negative_linear_command():
    state = scene()
    plan = straight(state, -0.025)
    assert validate_trajectory(plan, state, 10.0, Limits()) == ""
    command = Navigator(Limits()).step(state, plan, Scan(10.0, ()), 10.0)
    assert command.linear < 0.0
    assert command.angular == pytest.approx(0.0)


def test_reverse_curve_sampling_follows_unicycle_arc():
    start = Pose2D(0.0, 0.0, 0.0)
    end = Pose2D(-0.15 * math.sin(0.2), -0.15 * (1 - math.cos(0.2)), 0.2)
    pose, linear, angular = sample_trajectory(Trajectory(0.0, start, (end,) * 8), 0.125)
    assert (pose.x, pose.y, pose.theta) == pytest.approx(
        (-0.15 * math.sin(0.1), -0.15 * (1 - math.cos(0.1)), 0.1)
    )
    assert (linear, angular) == pytest.approx((-0.12, 0.8))


def test_joint_wheel_saturation_preserves_curvature():
    from rockbot_core.motion.diff_drive import body_twist, saturate, wheel_speeds

    linear, angular = saturate(-0.22, 2.0)
    assert angular / linear == pytest.approx(2.0 / -0.22)
    left, right = wheel_speeds(linear, angular)
    assert max(abs(left), abs(right)) == pytest.approx(0.22 / 0.033)
    assert body_twist(left, right) == pytest.approx((linear, angular))


def test_waypoint_rejects_excessive_combined_wheel_speed():
    state = scene()
    poses = tuple(
        Pose2D(-0.4 + 0.1 * math.sin(i * 0.5), 0.1 * (1 - math.cos(i * 0.5)), i * 0.5)
        for i in range(1, 9)
    )
    plan = Trajectory(state.stamp, state.robot, poses)
    assert "wheel speed" in validate_trajectory(plan, state, 10.0, Limits())


def test_scoring_requires_full_ball_crossing_inside_observed_posts():
    goal = ((0.8, 0.15), (0.8, 0.55))
    assert not goal_crossed((0.79, 0.35), (0.84, 0.35), goal)
    assert goal_crossed((0.84, 0.35), (0.86, 0.35), goal[::-1])
    assert not goal_crossed((0.79, 0.19), (0.86, 0.19), goal)


@pytest.mark.parametrize(
    "source,age",
    [("robot_observed_stamp", 0.76), ("ball_observed_stamp", 0.41), ("ball_observed_stamp", -0.1)],
)
def test_fresh_estimate_with_stale_or_future_visual_source_stops(source, age):
    state = replace(scene(), **{source: 10.0 - age})
    assert (
        "observation"
        in Navigator(Limits()).step(state, straight(state, 0.025), Scan(10.0, ()), 10.0).reason
    )


def test_prediction_and_field_state_round_trip_keep_visual_source_times():
    from rockbot_core.field import from_field_state, to_field_state

    state = replace(scene(), robot_velocity=(-0.1, 0.4), defender=(0.3, -0.2))
    predicted = replace(state, stamp=10.15)
    assert predicted.robot_observed_stamp == predicted.ball_observed_stamp == 10.0
    field_state = to_field_state(predicted)
    np.testing.assert_allclose(field_state.robot_velocity, (-0.1, 0.4))
    np.testing.assert_allclose(field_state.defender, (0.3, -0.2))
    assert from_field_state(field_state.copy()) == predicted


def test_ball_goal_transform_uses_observed_center_without_stretching():
    from rockbot_core.field import from_ball_goal_frame, to_ball_goal_frame

    goal = ((0.8, 0.1), (0.8, 0.5))
    ball = (0.8, -0.2)
    pose = (0.7, -0.1, math.pi / 2)
    encoded = to_ball_goal_frame(pose, ball, goal)
    assert encoded == pytest.approx((0.1, 0.1, 0.0))
    assert from_ball_goal_frame(encoded, ball, goal) == pytest.approx(pose)


def along_wall(y, theta=0.0, step=0.025, dy=0.0):
    state = replace(scene(), robot=Pose2D(-0.4, y, theta))
    poses = tuple(Pose2D(-0.4 + i * step, y + i * dy, theta) for i in range(1, 9))
    return state, Trajectory(state.stamp, state.robot, poses)


def test_footprint_outline_allows_driving_parallel_to_a_side_wall():
    # The Burger is 0.178 m wide. Treating it as a 0.13 m circle would wrongly reject this pose.
    state, plan = along_wall(0.75 - 0.10)
    assert validate_trajectory(plan, state, 10.0, Limits()) == ""
    command = Navigator(Limits()).step(state, plan, Scan(10.0, ()), 10.0)
    assert command.linear > 0


def test_plan_inside_wall_margin_may_leave_but_not_go_deeper():
    state, away = along_wall(0.75 - 0.095, theta=0.0, step=0.0, dy=-0.003)
    assert validate_trajectory(away, state, 10.0, Limits()) == ""
    state, deeper = along_wall(0.75 - 0.095, theta=0.0, step=0.0, dy=0.002)
    assert "footprint" in validate_trajectory(deeper, state, 10.0, Limits())


def test_defender_uses_footprint_outline_clearance():
    state = replace(scene(), defender=(-0.4, 0.25))
    plan = straight(state, 0.025)
    assert validate_trajectory(plan, state, 10.0, Limits()) == ""
    state = replace(scene(), defender=(-0.2, 0.05))
    assert "defender" in validate_trajectory(straight(state, 0.025), state, 10.0, Limits())
