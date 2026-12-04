import time

import numpy as np
import pytest

from rockbot_core.field import BALL_RADIUS, CONTROL_DT, FIELD_LENGTH, FIELD_WIDTH, goal_scored
from rockbot_core.sim.world import World

OUT_OF_THE_WAY = (0.85, 0.6)


@pytest.fixture(scope="module")
def world():
    world = World(scene="kickoff", seed=0, cameras=())
    yield world
    world.close()


def drive(world, linear, angular, seconds):
    states = [world.state()]
    for _ in range(round(seconds / CONTROL_DT)):
        states.append(world.step(linear, angular))
    return states


def ball_in_robot_frame(state):
    x, y, heading = state.robot
    dx, dy = state.ball[0] - x, state.ball[1] - y
    return dx * np.cos(heading) + dy * np.sin(heading), -dx * np.sin(heading) + dy * np.cos(heading)


def kick(world, velocity):
    vx, vy = velocity
    world.data.qvel[world.ball_qvel : world.ball_qvel + 6] = [
        vx,
        vy,
        0.0,
        -vy / BALL_RADIUS,
        vx / BALL_RADIUS,
        0.0,
    ]


def test_drive_straight_covers_forty_centimeters(world):
    world.place((-0.6, 0.0, 0.0), OUT_OF_THE_WAY)
    state = drive(world, 0.2, 0.0, 2.0)[-1]
    assert abs((state.robot[0] + 0.6) - 0.40) < 0.04
    assert abs(state.robot[1]) < 0.01


def test_turn_in_place_turns_one_radian(world):
    world.place((0.0, 0.0, 0.0), OUT_OF_THE_WAY)
    state = drive(world, 0.0, 1.0, 1.0)[-1]
    assert abs(state.robot[2] - 1.0) < 0.1
    assert np.hypot(*state.robot[:2]) < 0.01


def test_guide_pushes_the_ball_a_meter_and_keeps_it_in_front(world):
    world.place((-0.7, 0.025, 0.0), (-0.57, 0.0))
    states = drive(world, 0.15, 0.0, 8.0)
    for state in states:
        forward, lateral = ball_in_robot_frame(state)
        assert 0.05 < forward < 0.25
        assert abs(lateral) < 0.06
    assert states[-1].ball[0] - states[0].ball[0] > 1.0
    assert abs(ball_in_robot_frame(states[-1])[1]) < 0.01


def test_guide_keeps_the_ball_on_a_gentle_curve(world):
    world.place((-0.8, -0.5, 0.0), (-0.69, -0.5))
    for state in drive(world, 0.15, 0.15, 6.0):
        forward, lateral = ball_in_robot_frame(state)
        assert 0.05 < forward < 0.25
        assert abs(lateral) < 0.06


def test_walls_stop_the_robot(world):
    for start in ((-0.6, 0.0, np.pi), (0.0, 0.4, np.pi / 2), (0.3, -0.4, -np.pi / 3)):
        world.place(start, OUT_OF_THE_WAY)
        states = drive(world, 0.22, 0.0, 6.0)
        for state in states:
            assert abs(state.robot[0]) < FIELD_LENGTH / 2 - 0.06
            assert abs(state.robot[1]) < FIELD_WIDTH / 2 - 0.06
        assert abs(states[-1].robot_velocity[0]) < 0.02


def test_walls_stop_the_ball(world):
    kicks = (((0.0, 0.3), (0.0, 1.0)), ((-0.4, -0.2), (-1.0, -0.15)), ((0.5, -0.5), (0.7, -0.7)))
    for position, velocity in kicks:
        world.place((0.0, 0.0, 0.0) if position[1] > 0 else (0.5, 0.4, 0.0), position)
        kick(world, velocity)
        for state in drive(world, 0.0, 0.0, 3.0):
            assert abs(state.ball[1]) < FIELD_WIDTH / 2 - BALL_RADIUS + 0.002
            assert state.ball[0] > -FIELD_LENGTH / 2 + BALL_RADIUS - 0.002
            assert state.ball[0] < FIELD_LENGTH / 2 + 0.2


def test_a_fast_shot_does_not_tunnel_through_a_wall(world):
    world.place((0.5, -0.4, 0.0), (0.0, 0.0))
    kick(world, (0.0, 3.0))
    for state in drive(world, 0.0, 0.0, 2.0):
        assert abs(state.ball[1]) < FIELD_WIDTH / 2


def test_ball_rolls_less_than_a_meter_from_a_slow_kick(world):
    world.place((0.5, -0.6, 0.0), (-0.9, 0.5))
    kick(world, (0.3, 0.0))
    states = drive(world, 0.0, 0.0, 10.0)
    rolled = np.hypot(*(states[-1].ball - states[0].ball))
    assert 0.2 < rolled < 1.0
    assert np.hypot(*states[-1].ball_velocity) < 0.005


def test_a_ball_in_the_goal_stays_there(world):
    world.place((0.0, 0.0, 0.0), (1.08, 0.05))
    for state in drive(world, 0.0, 0.0, 5.0):
        assert goal_scored(state.ball)
    world.place((0.0, -0.5, 0.0), (0.6, 0.05))
    kick(world, (0.8, 0.0))
    scored = [goal_scored(state.ball) for state in drive(world, 0.0, 0.0, 6.0)]
    assert any(scored)
    assert all(scored[scored.index(True) :])


def test_runs_twenty_times_faster_than_real_time(world):
    world.place((-0.6, 0.0, 0.0), OUT_OF_THE_WAY)
    steps = 400
    start = time.perf_counter()
    for index in range(steps):
        world.step(0.2 * np.sin(index / 20), np.cos(index / 30))
        world.sensors()
    factor = steps * CONTROL_DT / (time.perf_counter() - start)
    assert factor > 20
