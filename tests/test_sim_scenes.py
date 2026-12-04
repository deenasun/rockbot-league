import numpy as np
import pytest

from rockbot_core.field import FIELD_LENGTH, FIELD_WIDTH, GOAL_CENTER, wrap_angle
from rockbot_core.sim.scenes import SEPARATION, WALL_MARGIN, list_scenes, sample_scene

SCENES = ["kickoff", "facing_away", "wrong_side", "defender", "corner"]
SEEDS = range(60)


def heading_to(start, end):
    return np.arctan2(end[1] - start[1], end[0] - start[0])


def angle_between(first, second):
    return abs(wrap_angle(first - second))


def lateral_offset(point, ball):
    """Return how far point is from the line through the ball and the goal center, with the sign telling which side."""
    direction = (GOAL_CENTER - ball) / np.linalg.norm(GOAL_CENTER - ball)
    offset = np.asarray(point[:2]) - ball
    return direction[0] * offset[1] - direction[1] * offset[0]


def inside(point, margin):
    return abs(point[0]) <= FIELD_LENGTH / 2 - margin and abs(point[1]) <= FIELD_WIDTH / 2 - margin


def test_the_five_scenes_are_listed_in_order():
    assert list_scenes()[:5] == SCENES


@pytest.mark.parametrize("name", SCENES)
def test_samples_are_deterministic_separated_and_inside_the_walls(name):
    balls = set()
    for seed in SEEDS:
        first, second = sample_scene(name, seed), sample_scene(name, seed)
        np.testing.assert_array_equal(first["robot"], second["robot"])
        np.testing.assert_array_equal(first["ball"], second["ball"])
        robot, ball, defender = first["robot"], first["ball"], first["defender"]
        assert inside(robot, WALL_MARGIN["robot"]) and inside(ball, WALL_MARGIN["ball"])
        assert np.hypot(*(robot[:2] - ball)) >= SEPARATION["robot_ball"]
        assert (defender is not None) == (name == "defender")
        if defender is not None:
            assert inside(defender, WALL_MARGIN["defender"])
            assert np.hypot(*(defender[:2] - robot[:2])) >= SEPARATION["robot_defender"]
        balls.add(tuple(np.round(ball, 6)))
    assert len(balls) == len(SEEDS)


def test_kickoff_puts_the_robot_behind_the_ball_facing_the_goal():
    for seed in SEEDS:
        start = sample_scene("kickoff", seed)
        robot, ball = start["robot"], start["ball"]
        assert abs(ball[0]) <= FIELD_LENGTH / 6 + 0.01
        assert np.hypot(*(robot[:2] - GOAL_CENTER)) > np.hypot(*(ball - GOAL_CENTER))
        assert angle_between(robot[2], heading_to(robot, GOAL_CENTER)) <= np.radians(20.01)


def test_facing_away_turns_the_robot_away_from_the_ball():
    for seed in SEEDS:
        start = sample_scene("facing_away", seed)
        robot, ball = start["robot"], start["ball"]
        assert np.hypot(*(robot[:2] - GOAL_CENTER)) > np.hypot(*(ball - GOAL_CENTER))
        assert angle_between(robot[2], heading_to(robot, ball)) >= np.radians(149.99)


def test_wrong_side_puts_the_robot_between_the_ball_and_the_goal_on_both_sides():
    sides = set()
    for seed in SEEDS:
        start = sample_scene("wrong_side", seed)
        robot, ball = start["robot"], start["ball"]
        assert np.hypot(*(robot[:2] - GOAL_CENTER)) < np.hypot(*(ball - GOAL_CENTER))
        assert abs(lateral_offset(robot, ball)) < 0.08
        sides.add(np.sign(lateral_offset(robot, ball)))
    assert sides == {-1.0, 1.0}


def test_defender_stands_between_the_ball_and_the_goal_with_room_on_both_sides():
    for seed in SEEDS:
        start = sample_scene("defender", seed)
        ball, defender = start["ball"], start["defender"]
        from_goal = np.hypot(*(defender[:2] - GOAL_CENTER))
        assert 0.45 <= from_goal <= 0.60
        assert np.hypot(*(ball - GOAL_CENTER)) - from_goal >= SEPARATION["ball_defender"]
        assert abs(lateral_offset(defender, ball)) < 0.07
        # There is open field on both sides of the defender.
        assert FIELD_WIDTH / 2 - abs(defender[1]) > 0.35


def test_corner_puts_the_ball_near_either_side_wall():
    sides = set()
    for seed in SEEDS:
        start = sample_scene("corner", seed)
        robot, ball = start["robot"], start["ball"]
        assert 0.48 <= abs(ball[1]) <= 0.63
        assert np.hypot(*(robot[:2] - ball)) >= 0.40
        sides.add(np.sign(ball[1]))
    assert sides == {-1.0, 1.0}
