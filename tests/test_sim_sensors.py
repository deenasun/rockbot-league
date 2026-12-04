import numpy as np
import pytest

from rockbot_core.field import CONTROL_DT, WHEEL_RADIUS
from rockbot_core.sim.world import ENCODER_TICK, LIDAR_RAYS, World

OUT_OF_THE_WAY = (0.85, 0.6)


@pytest.fixture(scope="module")
def world():
    world = World(scene="kickoff", seed=0, cameras=())
    yield world
    world.close()


def test_sensor_shapes(world):
    world.reset()
    sensors = world.sensors()
    assert sensors["odom"].shape == (3,)
    assert sensors["imu"].shape == (3,)
    assert sensors["wheel_positions"].shape == (2,)
    assert sensors["scan"].shape == (LIDAR_RAYS,)


def test_scan_sees_the_defender_and_not_the_low_walls_or_the_ball(world):
    world.place((0.0, 0.0, 0.0), (0.0, 0.4))
    assert not np.isfinite(world.sensors()["scan"]).any()
    world.place((0.0, 0.0, 0.0), (0.0, 0.4), defender=(0.6, 0.0, np.pi))
    scan = world.sensors()["scan"]
    hits = np.flatnonzero(np.isfinite(scan))
    assert 3 <= len(hits) <= 9
    assert all(min(angle, 360 - angle) <= 4 for angle in hits)
    assert abs(scan[0] - 0.63) < 0.04
    world.place((0.0, 0.0, np.pi / 2), (0.0, 0.4), defender=(0.6, 0.0, np.pi))
    scan = world.sensors()["scan"]
    assert np.isfinite(scan[270]) and not np.isfinite(scan[0])


def test_odometry_follows_the_robot_and_drifts_slowly(world):
    world.place((0.0, -0.3, 0.0), OUT_OF_THE_WAY)
    for _ in range(200):
        state = world.step(0.15, 0.5)
    error = np.hypot(*(world.sensors()["odom"][:2] - state.robot[:2]))
    assert 0.0005 < error < 0.03


def test_odometry_runs_away_when_the_wheels_slip_against_a_wall(world):
    world.place((0.0, 0.45, np.pi / 2), OUT_OF_THE_WAY)
    for _ in range(80):
        state = world.step(0.2, 0.0)
    error = np.hypot(*(world.sensors()["odom"][:2] - state.robot[:2]))
    assert error > 0.3


def test_imu_reads_the_turn_rate(world):
    world.place((0.0, 0.0, 0.0), OUT_OF_THE_WAY)
    for _ in range(20):
        world.step(0.0, 1.0)
    gyro_z, accel_x, accel_y = world.sensors()["imu"]
    assert abs(gyro_z - 1.0) < 0.05
    assert abs(accel_x) < 0.3 and abs(accel_y) < 0.3


def test_encoders_count_ticks_as_the_wheels_turn(world):
    world.place((-0.5, 0.0, 0.0), OUT_OF_THE_WAY)
    for _ in range(round(1.0 / CONTROL_DT)):
        world.step(0.2, 0.0)
    wheels = world.sensors()["wheel_positions"]
    np.testing.assert_allclose(wheels, 0.2 / WHEEL_RADIUS, rtol=0.05)
    np.testing.assert_allclose(wheels / ENCODER_TICK, np.round(wheels / ENCODER_TICK), atol=1e-6)


def test_observe_adds_tracker_noise_to_the_poses(world):
    world.place((0.0, 0.0, 0.0), (0.4, 0.2), defender=(0.6, -0.3, 1.0))
    truth = world.state()
    observations = [world.observe() for _ in range(400)]
    robot = np.array([observation.robot for observation in observations]) - truth.robot
    ball = np.array([observation.ball for observation in observations]) - truth.ball
    assert 0.007 < robot[:, 0].std() < 0.013 and 0.014 < robot[:, 2].std() < 0.026
    assert 0.007 < ball.std() < 0.013
    assert observations[0].defender is not None


def test_state_reports_the_body_twist(world):
    world.place((0.0, 0.0, 2.0), OUT_OF_THE_WAY)
    for _ in range(20):
        state = world.step(0.15, 0.5)
    np.testing.assert_allclose(state.robot_velocity, [0.15, 0.5], atol=0.02)
