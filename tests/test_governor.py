import math

import numpy as np

from rockbot_core.learning.governor import ACCEL, CARRY_SPEED, carrying, retime
from rockbot_core.learning.push_model import CONTACT
from rockbot_core.learning.recovery import clear_poses
from rockbot_core.types import Pose2D


def speeds(start, poses, dt=0.25):
    path = np.vstack([[start.x, start.y], np.asarray(poses)[:, :2]])
    return np.linalg.norm(np.diff(path, axis=0), axis=1) / dt


def test_a_fast_plan_is_capped_and_the_speed_ramps_up_from_the_current_speed():
    start = Pose2D(0.0, 0.0, 0.0)
    fast = [(0.08 * k, 0.0, 0.0) for k in range(1, 9)]  # 0.32 m/s
    out = retime(start, fast, current_speed=0.05, cap=CARRY_SPEED)
    v = speeds(start, out)
    assert v.max() <= CARRY_SPEED + 1e-9
    assert np.all(np.abs(np.diff(np.concatenate([[0.05], v]))) <= ACCEL * 0.25 + 1e-9)
    assert np.allclose(np.asarray(out)[:, 1], 0.0)  # same straight path


def test_a_plan_stays_on_its_own_path_and_never_goes_past_its_end():
    start = Pose2D(0.0, 0.0, 0.0)
    arc = [(0.1 * math.sin(0.2 * k), 0.1 * (1 - math.cos(0.2 * k)), 0.2 * k) for k in range(1, 9)]
    out = np.asarray(retime(start, arc, current_speed=0.2, cap=0.22))
    radius = np.hypot(out[:, 0], out[:, 1] - 0.1)
    assert np.allclose(radius, 0.1, atol=0.01)  # still on the circle, give or take the chords
    assert out[-1, 2] <= arc[-1][2] + 1e-9


def test_the_v_counts_as_carrying_only_with_the_ball_at_its_mouth():
    robot = Pose2D(0.0, 0.0, 0.0)
    assert carrying(robot, (CONTACT, 0.0))
    assert not carrying(robot, (0.0, CONTACT))  # beside the robot
    assert not carrying(robot, (0.5, 0.0))  # far ahead


def test_clearing_moves_straight_away_from_a_ball_beside_the_robot():
    robot = Pose2D(0.0, 0.0, 0.0)
    for ball in ((0.05, 0.17), (-0.08, 0.16)):  # ahead of the axle, then behind it
        poses = clear_poses(robot, ball)
        gaps = [math.hypot(ball[0] - x, ball[1] - y) for x, y, _ in poses]
        assert gaps[-1] > math.hypot(*ball) + 0.05
        assert all(abs(t) < 1e-9 for _, _, t in poses)
