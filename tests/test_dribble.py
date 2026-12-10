import math

import numpy as np

from rockbot_core.learning.dribble import dribble_poses, held
from rockbot_core.learning.push_model import CONTACT
from rockbot_core.types import Pose2D

GOAL = ((1.0, -0.2), (1.0, 0.2))


def at_nose(robot, bearing=0.0):
    return (robot.x + CONTACT * math.cos(robot.theta + bearing), robot.y + CONTACT * math.sin(robot.theta + bearing))


def test_a_held_ball_is_carried_toward_the_goal():
    robot = Pose2D(-0.3, 0.3, -0.4)  # ball in the V, heading roughly at the goal but off to the left
    poses = dribble_poses(robot, at_nose(robot), GOAL)
    assert poses is not None
    end = Pose2D(*poses[-1])
    ball_end = np.array(at_nose(end))
    assert np.linalg.norm(ball_end - (1.1, 0.0)) < np.linalg.norm(np.array(at_nose(robot)) - (1.1, 0.0)) - 0.2


def test_it_never_carries_the_ball_out_of_bounds_or_plans_for_a_ball_it_does_not_hold():
    near_line = Pose2D(0.0, 0.55, math.pi / 2)  # heading straight at the side line with the ball at the nose
    poses = dribble_poses(near_line, at_nose(near_line), GOAL)
    if poses is not None:
        for p in poses:
            assert abs(at_nose(Pose2D(*p))[1]) < 0.75 - 0.05
    robot = Pose2D(0.0, 0.0, 0.0)
    assert not held(robot, at_nose(robot, math.radians(50)))  # beside the V, not in it
    assert dribble_poses(robot, (0.5, 0.0), GOAL) is None  # not touching
