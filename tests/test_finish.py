import math

import numpy as np

from rockbot_core.field import BALL_RADIUS
from rockbot_core.learning.finish import (
    CONTACT,
    FINISH_DEPTH,
    STOP_DEPTH,
    V_CAPTURE,
    at_line,
    carry,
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
    """Where the ball ends: at the nose if it sits in the V guide, otherwise as the push model pushes it."""
    offset = np.asarray(ball) - (robot.x, robot.y)
    if abs(math.atan2(offset[1], offset[0]) - robot.theta) <= V_CAPTURE:
        return carry(Pose2D(*poses[-1]), (CONTACT, 0.0))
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


def test_a_ball_riding_off_to_one_side_of_the_v_is_still_finished():
    robot = Pose2D(0.8, -0.05, 0.0)
    ball = held(robot, math.radians(25))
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


def test_no_push_drags_the_ball_along_the_line_past_a_post():
    # robot coming in steeply near the right post: any arc that finishes would carry the ball outside the post
    robot = Pose2D(0.9, -0.3, math.radians(60))
    ball = held(robot)
    poses = finish_poses(robot, ball, GOAL)
    if poses is not None:
        end = end_of(robot, ball, poses)
        assert abs(depth_and_along(end, GOAL)[1]) <= 0.2 - BALL_RADIUS


def test_a_ball_at_the_line_against_the_front_counts_as_at_the_line():
    robot = Pose2D(1.0 - CONTACT, 0.0, 0.0)
    assert at_line(robot, held(robot), GOAL)
    away = Pose2D(0.5, 0.0, 0.0)
    assert not at_line(away, (1.0, 0.0), GOAL)  # the robot is not touching it
    early = Pose2D(0.6, 0.0, 0.0)
    assert not at_line(early, held(early), GOAL)  # still well short of the line


def test_a_robot_parked_at_the_goal_backs_out_once_the_ball_is_put_back_on_the_field():
    from rockbot_core.learning.finish import should_leave_goal

    parked = Pose2D(0.95, 0.0, 0.0)  # right after a goal, nose into the net
    assert should_leave_goal(parked, (0.0, 0.2), GOAL)
    assert not should_leave_goal(parked, (1.08, 0.0), GOAL)  # ball still in the goal
    assert not should_leave_goal(parked, (0.75, 0.0), GOAL)  # ball close behind: backing up would hit it
    lining_up = Pose2D(0.5, 0.0, 0.0)
    assert not should_leave_goal(lining_up, (0.65, 0.0), GOAL)  # behind the ball, away from the goal: just play
    facing_out = Pose2D(0.8, 0.0, math.radians(160))  # at the mouth facing the field (IMG_1129): backing up would go into the goal
    assert not should_leave_goal(facing_out, (0.0, 0.2), GOAL)


def test_goal_side_is_negative_behind_the_ball_and_positive_between_it_and_the_goal():
    from rockbot_core.learning.finish import goal_side

    ball = (0.0, 0.0)
    assert goal_side(Pose2D(-0.3, 0.0, 0.0), ball, GOAL) < -0.25  # behind the ball: a push goes toward the goal
    assert goal_side(Pose2D(0.3, 0.05, math.pi), ball, GOAL) > 0.25  # IMG_1301: between the ball and the goal, facing the ball
    assert abs(goal_side(Pose2D(0.0, 0.3, 0.0), ball, GOAL)) < 0.05  # level with it, off to the side
