import math

import numpy as np

from rockbot_core.field import BALL_RADIUS
from rockbot_core.learning.finish import (
    CONTACT,
    FINISH_DEPTH,
    STOP_DEPTH,
    depth_and_along,
    finish_poses,
    finished,
    should_finish,
)
from rockbot_core.learning.push_model import predict_ball
from rockbot_core.types import Pose2D

GOAL = ((1.0, -0.2), (1.0, 0.2))
LAB_GOAL = ((0.968, -0.277), (0.961, 0.279))  # the posts as calibrated on Dec 6


def held(robot, bearing=0.0):
    return np.array([robot.x + CONTACT * math.cos(robot.theta + bearing), robot.y + CONTACT * math.sin(robot.theta + bearing)])


def end_of(robot, ball, poses):
    end, _, _, _ = predict_ball(robot, [Pose2D(*p) for p in poses], ball, 0.25)
    return end


def test_a_ball_on_the_line_is_not_finished_and_one_fully_past_with_margin_is():
    assert not finished((1.0, 0.0), GOAL)
    assert not finished((1.0 + BALL_RADIUS, 0.0), GOAL)  # whole ball just past the line: inside the margin
    assert finished((1.0 + FINISH_DEPTH, 0.0), GOAL)
    assert not finished((1.0 + FINISH_DEPTH, 0.3), GOAL)  # past the line outside the posts


def test_the_push_ends_with_the_whole_ball_three_centimeters_past_the_line_and_stops():
    robot = Pose2D(0.75, 0.05, 0.1)
    ball = held(robot)
    poses = finish_poses(robot, ball, GOAL)
    assert poses is not None
    depth, along = depth_and_along(end_of(robot, ball, poses), GOAL)
    assert abs(depth - STOP_DEPTH) < 0.01
    assert depth - BALL_RADIUS >= 0.03
    assert abs(along) < 0.2 - BALL_RADIUS
    assert np.allclose(poses[-1], poses[-2])  # it stops: the last waypoints repeat the same pose


def test_a_ball_riding_off_to_one_side_is_still_finished():
    robot = Pose2D(0.8, -0.05, 0.0)
    ball = held(robot, math.radians(30))
    poses = finish_poses(robot, ball, GOAL)
    assert poses is not None
    assert finished(end_of(robot, ball, poses), GOAL)


def test_it_works_on_the_slanted_lab_goal():
    robot = Pose2D(0.7, -0.1, 0.0)
    ball = held(robot)
    poses = finish_poses(robot, ball, LAB_GOAL)
    assert poses is not None
    assert finished(end_of(robot, ball, poses), LAB_GOAL)


def test_it_leaves_the_ball_to_the_model_when_no_slow_push_finishes_it():
    robot = Pose2D(0.75, 0.0, 0.0)
    assert not should_finish(robot, (0.6, 0.0), GOAL)  # ball behind the robot
    assert not should_finish(robot, held(robot, math.radians(70)), GOAL)  # ball past the slip angle
    far = Pose2D(0.3, 0.0, 0.0)
    assert not should_finish(far, held(far), GOAL)  # too far from the line
    sideways = Pose2D(0.85, -0.1, math.pi / 2)
    assert not should_finish(sideways, held(sideways), GOAL)  # headed along the line, not into the goal
    done = Pose2D(1.0 + FINISH_DEPTH - CONTACT, 0.0, 0.0)
    assert not should_finish(done, held(done), GOAL)  # already finished
