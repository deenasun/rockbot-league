import math

from rockbot_core.learning.recovery import BACK_SECONDS, CONTACT, STUCK_SECONDS, StuckRecovery, back_off_poses
from rockbot_core.types import Pose2D, State

GOAL = ((1.0, -0.2), (1.0, 0.2))


def state(t, robot, ball):
    return State(t, robot, ball, (0.0, 0.0), GOAL)


def test_a_ball_pinned_against_the_front_triggers_a_back_off_after_three_seconds():
    recovery = StuckRecovery()
    # ball pressed on the outside of the post at (1.0, -0.2)
    robot = Pose2D(0.79, -0.32, 0.3)
    ball = (robot.x + CONTACT * math.cos(0.3), robot.y + CONTACT * math.sin(0.3))
    t, fired = 0.0, False
    while t < STUCK_SECONDS - 0.2:
        assert not recovery.update(state(t, robot, ball))
        t += 0.2
    while not fired and t < STUCK_SECONDS + 0.5:
        fired = recovery.update(state(t, robot, ball))
        t += 0.2
    assert fired
    # it keeps backing off for BACK_SECONDS, then plans normally again
    assert recovery.update(state(t + BACK_SECONDS - 0.3, robot, ball))
    assert not recovery.update(state(t + BACK_SECONDS + 0.1, Pose2D(0.5, -0.4, 0.3), (0.0, 0.0)))


def test_a_ball_being_pushed_along_never_triggers_it():
    recovery = StuckRecovery()
    for k in range(40):
        robot = Pose2D(0.1 * k * 0.2, 0.0, 0.0)
        assert not recovery.update(state(0.2 * k, robot, (robot.x + CONTACT, 0.0)))


def test_a_ball_in_the_goal_is_a_goal_not_a_pin():
    recovery = StuckRecovery()
    robot = Pose2D(0.9, 0.0, 0.0)
    for k in range(30):
        assert not recovery.update(state(0.2 * k, robot, (1.04, 0.0)))


def test_back_off_poses_go_straight_back_twenty_cm_over_two_seconds():
    poses = back_off_poses(Pose2D(0.5, 0.2, math.pi / 2))
    assert abs(poses[-1][0] - 0.5) < 1e-9 and abs(poses[-1][1] - 0.0) < 1e-9 and abs(poses[-1][2] - math.pi / 2) < 1e-9


def test_pausing_behind_a_still_ball_in_the_middle_of_the_field_does_not_trigger_it():
    recovery = StuckRecovery()
    robot = Pose2D(0.0, 0.0, 0.0)
    for k in range(40):
        assert not recovery.update(state(0.2 * k, robot, (CONTACT, 0.0)))


def test_turning_in_place_beside_a_ball_at_the_post_does_not_trigger_it():
    recovery = StuckRecovery()
    for k in range(40):
        robot = Pose2D(0.79 - 0.002 * k, -0.32, 0.3)  # creeping back while it lines up
        assert not recovery.update(state(0.2 * k, robot, (0.79 + CONTACT * math.cos(0.3), -0.32 + CONTACT * math.sin(0.3))))


def test_a_missed_ball_beside_the_robot_gets_a_reverse_that_swings_the_nose_back_to_it():
    import math as m

    from rockbot_core.learning.recovery import missed, realign_poses

    robot = Pose2D(0.0, 0.0, 0.0)
    beside = (0.08, 0.2)  # just missed: off the left front, outside the V
    assert missed(robot, beside)
    poses = realign_poses(robot, beside)
    end = Pose2D(*poses[-1])
    assert end.x < robot.x  # it reversed
    bearing = abs(m.remainder(m.atan2(beside[1] - end.y, beside[0] - end.x) - end.theta, m.tau))
    assert bearing < m.radians(20)  # and now faces the ball
    assert not missed(robot, (0.3, 0.0))  # ball ahead in the V's path
    assert not missed(robot, (-0.2, 0.05))  # ball behind: reversing would hit it


def test_the_orbit_drives_around_the_ball_without_touching_it():
    import math as m

    from rockbot_core.learning.recovery import ORBIT_RADIUS, orbit_poses

    ball = (0.0, 0.0)
    robot = Pose2D(ORBIT_RADIUS, 0.0, m.pi / 2)  # beside the ball, heading counterclockwise around it
    poses = orbit_poses(robot, ball, behind_angle=m.pi, direction=1.0)
    gaps = [m.hypot(x, y) for x, y, _ in poses]
    assert min(gaps) > 0.2  # never on the ball
    end_angle = m.atan2(poses[-1][1], poses[-1][0])
    assert end_angle > m.radians(45)  # 2 s at 0.15 m/s on a 0.3 m circle is about 1 rad (57 degrees)
