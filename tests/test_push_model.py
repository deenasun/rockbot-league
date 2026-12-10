import math

import numpy as np

from rockbot_core.learning.push_model import CONTACT, plan_score, predict_ball, rank
from rockbot_core.types import Pose2D

GOAL = ((1.0, -0.2), (1.0, 0.2))


def straight(start, heading, step=0.04):
    return [Pose2D(start.x + k * step * math.cos(heading), start.y + k * step * math.sin(heading), heading) for k in range(1, 9)]


def test_a_centered_ball_is_pushed_straight_ahead():
    start = Pose2D(0.0, 0.0, 0.0)
    end, direction, pushing, _ = predict_ball(start, straight(start, 0.0), (CONTACT, 0.0), 0.25)
    assert pushing and abs(end[1]) < 1e-9 and end[0] > CONTACT + 0.3 and direction[0] > 0.999


def test_an_off_center_ball_drifts_further_to_its_side():
    start = Pose2D(0.0, 0.0, 0.0)
    ball = (CONTACT * math.cos(-0.4), CONTACT * math.sin(-0.4))
    end, direction, pushing, _ = predict_ball(start, straight(start, 0.0), ball, 0.25)
    assert end[1] < ball[1] and direction[1] < 0


def test_a_plan_the_ball_never_touches_has_no_score():
    start = Pose2D(0.0, 0.0, 0.0)
    assert plan_score(start, straight(start, math.pi), (0.5, 0.0), GOAL, 0.25) is None


def test_pushing_the_ball_toward_the_goal_ranks_above_pushing_it_away_or_missing_it():
    start = Pose2D(0.4, 0.0, 0.0)
    ball = (0.4 + CONTACT, 0.0)
    plans = [
        np.array([[p.x, p.y, p.theta] for p in straight(start, 0.0, step=-0.02)]),  # backs away, never pushes
        np.array([[p.x, p.y, p.theta] for p in straight(start, 0.0)]),  # pushes it at the goal
    ]
    assert rank(start, plans, ball, GOAL, 0.25)[0] == 1


def test_a_ball_pushed_into_a_post_stops_there():
    start = Pose2D(0.7, 0.2, 0.0)
    end, _, _, pinned = predict_ball(start, straight(start, 0.0), (0.7 + CONTACT, 0.2), 0.25, posts=GOAL)
    assert pinned and np.linalg.norm(end - np.array(GOAL[1])) >= 0.069


def test_slipping_the_ball_past_the_post_ranks_above_pinning_it():
    start = Pose2D(0.7, 0.17, 0.0)
    ball = (0.7 + CONTACT, 0.17)
    into_post = np.array([[p.x, p.y, p.theta] for p in straight(start, 0.0)])
    into_mouth = np.array([[p.x, p.y, p.theta] for p in straight(start, -0.6)])
    assert rank(start, [into_post, into_mouth], ball, GOAL, 0.25)[0] == 1


def test_closing_in_on_a_ball_beside_the_robot_counts_as_a_side_slap():
    import math

    from rockbot_core.learning.push_model import side_contact

    robot = Pose2D(0.0, 0.0, 0.0)
    beside = (0.05, 0.17)  # ball off the robot's left front, outside the V
    turn_in = [Pose2D(0.02 * k, 0.01 * k, 0.15 * k) for k in range(1, 9)]  # drive forward while turning left into it
    assert side_contact(robot, turn_in, beside, 0.25)
    away = [Pose2D(-0.03 * k, 0.0, 0.0) for k in range(1, 9)]
    assert not side_contact(robot, away, beside, 0.25)
    ahead = (0.3, 0.0)
    straight = [Pose2D(0.03 * k, 0.0, 0.0) for k in range(1, 9)]
    assert not side_contact(robot, straight, ahead, 0.25)  # a ball met by the inside of the V is a push, not a slap


def test_a_push_that_sends_the_ball_out_of_bounds_ranks_behind_plans_that_do_not_touch_it():
    from rockbot_core.learning.push_model import OUT_COST, boundary_margin

    # ball near the left side line (y = 0.75), robot behind it pointing out of bounds
    start = Pose2D(-0.2, 0.45, math.pi / 2)
    ball = (-0.2, 0.45 + CONTACT)
    out = np.array([[p.x, p.y, p.theta] for p in straight(start, math.pi / 2)])
    stay = np.array([[p.x, p.y, p.theta] for p in straight(start, math.pi / 2, step=-0.02)])  # backs away, never touches
    assert boundary_margin(start, [Pose2D(*p) for p in out], ball, 0.25, GOAL) < 0
    assert plan_score(start, [Pose2D(*p) for p in out], ball, GOAL, 0.25) == OUT_COST
    assert rank(start, [out, stay], ball, GOAL, 0.25)[0] == 1


def test_the_goal_mouth_is_not_out_of_bounds():
    from rockbot_core.learning.push_model import boundary_margin

    start = Pose2D(0.7, 0.0, 0.0)
    poses = [Pose2D(*p) for p in [[p.x, p.y, p.theta] for p in straight(start, 0.0)]]
    assert boundary_margin(start, poses, (0.7 + CONTACT, 0.0), 0.25, GOAL) > 0


def test_without_extras_the_ranking_ignores_the_boundary_as_on_dec_6():
    start = Pose2D(-0.2, 0.45, math.pi / 2)
    ball = (-0.2, 0.45 + CONTACT)
    out = np.array([[p.x, p.y, p.theta] for p in straight(start, math.pi / 2)])
    stay = np.array([[p.x, p.y, p.theta] for p in straight(start, math.pi / 2, step=-0.02)])
    assert rank(start, [out, stay], ball, GOAL, 0.25)[0] == 1
    assert rank(start, [out, stay], ball, GOAL, 0.25, extras=False)[0] == 0  # pushing plans first, as before


def test_a_plan_that_pushes_the_ball_away_from_the_goal_ranks_behind_one_that_goes_around():
    from rockbot_core.learning.push_model import pushes_away

    # IMG_1123: robot between the ball and the goal, facing the ball, so a push sends it toward the far line
    start = Pose2D(0.0, 0.0, math.pi)
    ball = (-CONTACT, 0.0)
    push_away = np.array([[p.x, p.y, p.theta] for p in straight(start, math.pi)])
    around = np.array([[0.0 - 0.02 * k, 0.04 * k, math.pi / 2] for k in range(1, 9)])  # steps aside without touching it
    assert pushes_away(start, [Pose2D(*p) for p in push_away], ball, GOAL, 0.25)
    assert rank(start, [push_away, around], ball, GOAL, 0.25, no_away=True)[0] == 1
    assert rank(start, [push_away, around], ball, GOAL, 0.25, extras=False, no_away=True)[0] == 1
    toward = Pose2D(-0.4, 0.0, 0.0)  # behind the ball pushing at the goal: not away
    assert not pushes_away(toward, straight(toward, 0.0), (-0.4 + CONTACT, 0.0), GOAL, 0.25)


def test_a_plan_that_passes_close_to_the_ball_counts_as_touching_it():
    from rockbot_core.learning.flow import comes_close

    start = Pose2D(0.0, 0.0, 0.0)
    ball = (0.4, 0.05)
    straight_at = [Pose2D(0.05 * k, 0.0, 0.0) for k in range(1, 9)]  # drives right past it
    wide = [Pose2D(0.05 * k, -0.03 * k, -0.5) for k in range(1, 9)]  # swings wide of it
    assert comes_close(start, straight_at, ball)
    assert not comes_close(start, wide, ball)
