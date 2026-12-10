import math
from dataclasses import replace

import pytest

from rockbot_core.control import Navigator, checked_plan, sample_trajectory, validate_trajectory
from rockbot_core.planning import GeometricPlanner
from rockbot_core.types import Limits, Pose2D, Scan, State, Trajectory


def state(stamp=10.0, pose=None):
    return State(
        stamp, pose or Pose2D(-0.5, 0.0, 0.0), (0.0, 0.0), (0.0, 0.0), ((0.8, -0.3), (0.8, 0.3))
    )


def straight(s=None):
    s = s or state()
    return Trajectory(
        s.stamp, s.robot, tuple(Pose2D(s.robot.x + 0.025 * i, s.robot.y, 0.0) for i in range(1, 9))
    )


def test_baseline_outputs_drivable_eight_pose_horizon():
    s = state()
    plan = GeometricPlanner(Limits()).plan(s)
    assert len(plan.poses) == 8
    assert plan.dt == 0.25
    assert validate_trajectory(plan, s, 10.0, Limits()) == ""
    assert plan.poses[-1].x > s.robot.x


def test_empty_planner_error_uses_geometric_fallback():
    def fail():
        raise RuntimeError()

    plan, rejection = checked_plan(fail, state(), Limits(), GeometricPlanner(Limits()), "flow")
    assert rejection == "RuntimeError"
    assert plan.planner.startswith("geometric")


def test_wrong_side_approach_does_not_drive_through_ball():
    s = state(pose=Pose2D(0.5, 0.0, math.pi))
    plan = GeometricPlanner(Limits()).plan(s)
    assert min(math.hypot(p.x, p.y) for p in plan.poses) > 0.2


@pytest.mark.parametrize(
    "change",
    [
        {"stamp": 9.0},
        {"stamp": 11.0},
        {"dt": 0.0},
        {"dt": float("nan")},
        {"poses": ()},
        {"poses": (Pose2D(float("nan"), 0, 0),) * 8},
        {"poses": (Pose2D(1.1, 0, 0),) * 8},
        {"poses": tuple(Pose2D(-0.5, 0.02 * i, 0) for i in range(1, 9))},
        {"poses": tuple(Pose2D(-0.5 + 0.2 * i, 0, 0) for i in range(1, 9))},
    ],
)
def test_malformed_or_unexecutable_plan_rejected(change):
    assert validate_trajectory(replace(straight(), **change), state(), 10.0, Limits())


def test_interpolation_wraps_heading_at_pi():
    p = Trajectory(0.0, Pose2D(1, 1, math.radians(179)), (Pose2D(1, 1, math.radians(-179)),) * 8)
    pose, _, _ = sample_trajectory(p, 0.125)
    assert abs(abs(pose.theta) - math.pi) < 1e-6


def test_delay_uses_elapsed_time_not_restarted_plan():
    pose, _, _ = sample_trajectory(straight(), 0.4)
    assert pose.x == pytest.approx(-0.46)


@pytest.mark.parametrize(
    "s,scan,now",
    [
        (replace(state(), valid=False), Scan(10.0, ()), 10.0),
        (state(), None, 10.0),
        (state(), Scan(9.0, ()), 10.0),
        (state(), Scan(11.0, ()), 10.0),
        (state(), Scan(10.0, ((0.1, 0.0),)), 10.0),
        (state(), Scan(10.0, ()), 11.0),
        (replace(state(), robot=Pose2D(float("nan"), 0, 0)), Scan(10.0, ()), 10.0),
    ],
)
def test_invalid_inputs_stop_immediately(s, scan, now):
    nav = Navigator(Limits())
    nav.step(state(), straight(), Scan(10.0, ()), 10.0)
    cmd = nav.step(s, straight(), scan, now)
    assert (cmd.linear, cmd.angular) == (0.0, 0.0)
    assert cmd.reason


def test_valid_motion_is_acceleration_limited_and_estop_bypasses_ramp():
    nav = Navigator(Limits())
    cmd = nav.step(state(), straight(), Scan(10.0, ()), 10.0)
    assert 0 < cmd.linear <= 0.4 * 0.05 + 1e-6
    cmd = nav.step(state(), straight(), Scan(10.0, ()), 10.05, estop=True)
    assert cmd.linear == cmd.angular == 0
    assert cmd.reason == "emergency stop"


def test_obstacle_farther_along_path_prevents_motion():
    cmd = Navigator(Limits()).step(state(), straight(), Scan(10.0, ((0.3, 0.0),)), 10.0)
    assert cmd.linear == 0
    assert "obstacle" in cmd.reason


def test_invalid_state_never_generates_plan():
    with pytest.raises(ValueError):
        GeometricPlanner(Limits()).plan(replace(state(), valid=False))


def test_ball_near_goal_keeps_pushing_until_entire_ball_crosses():
    s = replace(state(pose=Pose2D(0.60, 0.0, 0.0)), ball=(0.785, 0.0))
    plan = GeometricPlanner(Limits()).plan(s)
    assert plan.poses[0].x > s.robot.x
    after = replace(s, ball=(0.86, 0.0))
    assert GeometricPlanner(Limits()).plan(after).poses == (after.robot,) * 8


def test_regressing_stream_stops_until_it_exceeds_last_accepted_stamp():
    nav = Navigator(Limits())
    assert nav.step(state(), straight(), Scan(10.0, ()), 10.0).linear > 0
    old = state(9.95)
    assert nav.step(old, straight(old), Scan(9.95, ()), 10.05).linear == 0
    assert nav.step(state(), straight(), Scan(10.0, ()), 10.1).linear == 0
    new = state(10.15)
    assert nav.step(new, straight(new), Scan(10.15, ()), 10.15).linear > 0


def test_wrong_side_robot_makes_progress_to_staging_without_stalling():
    s = state(pose=Pose2D(0.25, 0.0, math.pi))
    planner = GeometricPlanner(Limits())
    reached = False
    for i in range(160):
        plan = planner.plan(s)
        s = replace(s, robot=plan.poses[0], stamp=10.0 + 0.25 * (i + 1))
        if s.robot.x < -0.2 and abs(s.robot.y) < 0.07:
            reached = True
            break
    assert reached


def test_geometric_fallback_can_reorient_when_already_near_ball():
    s = State(
        10,
        Pose2D(0.807368, -0.027916, 0.294288),
        (0.993861, 0.029107),
        (0, 0),
        ((1, -0.2), (1, 0.2)),
    )
    plan = GeometricPlanner(Limits()).plan(s)
    assert abs(plan.poses[0].theta - s.robot.theta) > 0.1
    assert validate_trajectory(plan, s, 10, Limits()) == ""


def test_lidar_points_on_the_goal_frame_do_not_stop_a_push_but_others_do():
    from rockbot_core.control import outside_goal

    # robot 25 cm in front of the goal line at x 0.8, pushing straight at it; the scan sees both posts and the net behind them
    s = state(pose=Pose2D(0.55, 0.0, 0.0))
    goal_points = ((0.25, -0.3), (0.25, 0.3), (0.4, 0.0), (0.3, -0.2))  # robot frame: posts at the line, net behind
    nav = Navigator(Limits())
    assert nav.step(s, straight(s), Scan(10.0, goal_points), 10.0).reason == ""
    # a box on the path in front of the goal line still stops it
    nav = Navigator(Limits())
    assert nav.step(s, straight(s), Scan(10.0, goal_points + ((0.12, 0.0),)), 10.0).reason.startswith("obstacle")
    import numpy as np

    kept = outside_goal(np.array(goal_points + ((0.12, 0.0),)), s.robot, s.goal, 0.08)
    assert kept.tolist() == [[0.12, 0.0]]


def test_lidar_points_on_the_walls_do_not_freeze_a_robot_in_a_corner():
    # robot in the far left corner, facing the middle of the field; the scan sees the two walls right beside it
    heading = math.atan2(0.57, 0.82)
    s = state(pose=Pose2D(-0.82, -0.57, heading))
    c, si = math.cos(heading), math.sin(heading)

    def robot_frame(x, y):
        dx, dy = x + 0.82, y + 0.57
        return (c * dx + si * dy, -si * dx + c * dy)

    walls = tuple(robot_frame(-1.0, y) for y in (-0.7, -0.6, -0.5)) + tuple(robot_frame(x, -0.75) for x in (-0.9, -0.8, -0.7))
    ahead = Trajectory(s.stamp, s.robot, tuple(Pose2D(-0.82 + 0.025 * i * c, -0.57 + 0.025 * i * si, heading) for i in range(1, 9)))
    nav = Navigator(Limits())
    assert nav.step(s, ahead, Scan(10.0, walls), 10.0).reason == ""
    # a box in the field right in front of it still stops it
    nav = Navigator(Limits())
    assert nav.step(s, ahead, Scan(10.0, walls + ((0.12, 0.0),)), 10.0).reason.startswith("obstacle")


def test_a_ball_too_close_to_the_far_line_for_a_straight_push_gets_an_angled_push():
    import numpy as np

    # IMG_1306: the ball 20 cm from the far line; the point 28 cm behind it, straight away from the goal, is off the field
    limits = Limits()
    planner = GeometricPlanner(limits)
    s = State(10.0, Pose2D(-0.5, 0.3, 0.0), (-0.8, 0.2), (0.0, 0.0), ((0.8, -0.3), (0.8, 0.3)))
    u, turn, _ = planner.push_direction(s, np.array(s.ball), np.array([1.0, 0.0]))
    assert turn != 0.0 and u[0] > 0.1 and u[1] < 0  # still pushes it up the field, at an angle, toward the middle
    plan = planner.plan(s)
    assert plan.planner != "geometric:staging_outside_field"
    assert validate_trajectory(plan, s, 10.0, limits) == ""
    # a ball in the open needs no angle
    assert planner.push_direction(s, np.array([0.0, 0.0]), np.array([1.0, 0.0]))[1] == 0.0


def test_on_a_tape_field_the_robot_may_reach_past_the_side_and_far_lines_but_not_the_goal_end():
    goal = ((0.8, -0.3), (0.8, 0.3))
    tape = Limits(overhang=0.10)
    walls = Limits()
    near_side = Pose2D(0.0, 0.75 - 0.08, 0.0)  # outline about 6 cm past the side line
    assert walls.footprint_depths(near_side, goal)[0] > 0
    assert tape.footprint_depths(near_side, goal)[0] == 0
    near_far = Pose2D(-1.0 + 0.08, 0.0, 0.0)  # past the far end line
    assert tape.footprint_depths(near_far, goal)[0] == 0
    too_far = Pose2D(0.0, 0.75 + 0.02, 0.0)  # outline 15 cm past the line: more than the overhang
    assert tape.footprint_depths(too_far, goal)[0] > 0
    beside_goal = Pose2D(0.8 - 0.04, 0.5, 0.0)  # at the goal end, beside the posts: still strict
    assert tape.footprint_depths(beside_goal, goal)[0] == walls.footprint_depths(beside_goal, goal)[0] > 0


def test_a_robot_already_too_close_may_back_away_but_not_drive_closer():
    # added by me
    # IMG_1128: next to a water bottle, the robot refused every command, backing away included
    s = state()
    away = Trajectory(s.stamp, s.robot, tuple(Pose2D(s.robot.x - 0.02 * i, s.robot.y, 0.0) for i in range(1, 9)))
    bottle = Scan(10.0, ((0.1, 0.0),))  # 10 cm ahead, inside the stop distance
    assert Navigator(Limits(), escape=True).step(s, away, bottle, 10.0).linear < 0
    assert Navigator(Limits(), escape=True).step(s, straight(), bottle, 10.0).linear == 0
    assert Navigator(Limits()).step(s, away, bottle, 10.0).reason == "obstacle at robot footprint"  # off by default, as before
