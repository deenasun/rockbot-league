import math

import pytest

from rockbot_core.lidar import scan_points
from rockbot_core.types import Pose2D


def test_laser_hits_transform_to_base_frame():
    points, valid = scan_points(
        [1.0] * 360, 0.0, math.pi / 180, 0.1, 4.0, Pose2D(0.1, 0, math.pi / 2)
    )
    assert valid
    assert points[0] == pytest.approx((0.1, 1.0))


@pytest.mark.parametrize("ranges", [[0.0] * 360, [float("nan")] * 360, [], [1.0] * 10])
def test_invalid_or_partial_scan_does_not_look_clear(ranges):
    _, valid = scan_points(ranges, 0.0, math.pi / 180, 0.1, 4.0, Pose2D(0, 0, 0))
    assert not valid


def test_infinite_no_returns_are_clear_but_negative_infinity_is_invalid():
    assert scan_points([float("inf")] * 360, 0, math.pi / 180, 0.1, 4, Pose2D(0, 0, 0))[1]
    assert not scan_points([-float("inf")] * 360, 0, math.pi / 180, 0.1, 4, Pose2D(0, 0, 0))[1]


def test_one_too_close_return_is_not_a_tolerable_dropout():
    assert not scan_points(
        [-float("inf")] + [float("inf")] * 359, 0, math.pi / 180, 0.1, 4, Pose2D(0, 0, 0)
    )[1]


def test_beams_with_no_return_are_clear_space_until_nearly_the_whole_scan_is_blank():
    # the lab on Dec 9: the field walls sit below the LiDAR, and 28% of beams found nothing
    lab = [1.0] * 260 + [float("nan")] * 100
    assert scan_points(lab, 0.0, math.pi / 180, 0.1, 4.0, Pose2D(0, 0, 0))[1]
    dead = [1.0] * 60 + [float("nan")] * 300
    assert not scan_points(dead, 0.0, math.pi / 180, 0.1, 4.0, Pose2D(0, 0, 0))[1]
