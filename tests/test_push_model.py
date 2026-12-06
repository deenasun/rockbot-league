import math

import numpy as np

from rockbot_core.learning.push_model import CONTACT, plan_score, predict_ball, rank
from rockbot_core.types import Pose2D

GOAL = ((1.0, -0.2), (1.0, 0.2))


def straight(start, heading, step=0.04):
    return [Pose2D(start.x + k * step * math.cos(heading), start.y + k * step * math.sin(heading), heading) for k in range(1, 9)]


def test_a_centered_ball_is_pushed_straight_ahead():
    start = Pose2D(0.0, 0.0, 0.0)
    end, direction, pushing = predict_ball(start, straight(start, 0.0), (CONTACT, 0.0), 0.25)
    assert pushing and abs(end[1]) < 1e-9 and end[0] > CONTACT + 0.3 and direction[0] > 0.999


def test_an_off_center_ball_drifts_further_to_its_side():
    start = Pose2D(0.0, 0.0, 0.0)
    ball = (CONTACT * math.cos(-0.4), CONTACT * math.sin(-0.4))
    end, direction, pushing = predict_ball(start, straight(start, 0.0), ball, 0.25)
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
