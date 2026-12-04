import numpy as np

from rockbot.sensing.ball_filter import BallFilter


def roll(position, velocity, friction, duration, dt, deceleration=0.0):
    """True ball positions and velocities: exponential decay plus an optional constant rolling deceleration."""
    position = np.array(position, dtype=float)
    velocity = np.array(velocity, dtype=float)
    positions, velocities = [], []
    for _ in range(int(round(duration / dt))):
        positions.append(position.copy())
        velocities.append(velocity.copy())
        speed = np.hypot(*velocity)
        if speed > 0:
            velocity = velocity * max(0.0, speed - deceleration * dt) / speed
        velocity = velocity * np.exp(-friction * dt)
        position = position + velocity * dt
    return np.array(positions), np.array(velocities)


def track(positions, dt, noise, seed=0, drops=()):
    rng = np.random.default_rng(seed)
    ball = BallFilter()
    estimates, velocities = [], []
    for i, position in enumerate(positions):
        ball.predict(dt)
        if not any(start <= i * dt < end for start, end in drops):
            ball.update(position + rng.normal(0, noise, 2))
        estimates.append(ball.position)
        velocities.append(ball.velocity)
    return ball, np.array(estimates), np.array(velocities)


def test_velocity_and_short_prediction():
    dt = 1 / 30
    positions, velocities = roll([-0.6, 0.1], [0.6, -0.2], friction=0.5, duration=2.0, dt=dt)
    ball, estimates, estimated_velocities = track(positions[:45], dt, noise=0.005)
    assert np.hypot(*(estimated_velocities[-1] - velocities[44])) < 0.05
    future = ball.predicted_position(0.5)
    assert np.hypot(*(future - positions[44 + 15])) < 0.03


def test_constant_deceleration_ball_still_tracks():
    dt = 1 / 30
    positions, velocities = roll([0.0, 0.0], [0.5, 0.3], friction=0.0, duration=1.5, dt=dt, deceleration=0.3)
    _, estimates, estimated_velocities = track(positions, dt, noise=0.005)
    assert np.hypot(*(estimated_velocities[-1] - velocities[-1])) < 0.1
    assert np.hypot(*(estimates[-1] - positions[-1])) < 0.015


def test_coasts_through_dropout():
    dt = 1 / 30
    positions, _ = roll([-0.5, 0.0], [0.4, 0.1], friction=0.5, duration=2.0, dt=dt)
    _, estimates, _ = track(positions, dt, noise=0.005, drops=[(1.0, 1.5)])
    last_blind = int(round(1.5 / dt)) - 1
    assert np.hypot(*(estimates[last_blind] - positions[last_blind])) < 0.03


def test_rejects_outlier_and_holds_still_ball():
    rng = np.random.default_rng(1)
    ball = BallFilter()
    for _ in range(60):
        ball.predict(1 / 30)
        ball.update(np.array([0.2, 0.3]) + rng.normal(0, 0.005, 2))
    assert np.hypot(*ball.velocity) < 0.05
    ball.predict(1 / 30)
    assert not ball.update([1.2, -0.5])
    assert np.hypot(*(ball.position - [0.2, 0.3])) < 0.01
