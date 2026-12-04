import numpy as np

from rockbot.field import wrap_angle
from rockbot.sensing.ekf import RobotEKF


def drive_circle(duration=20.0, dt=0.02, speed=0.2, yaw_rate=0.5):
    times = np.arange(0.0, duration, dt)
    poses = np.zeros((len(times), 3))
    pose = np.array([-0.5, -0.3, 0.3])
    for i in range(len(times)):
        poses[i] = pose
        heading = pose[2] + 0.5 * yaw_rate * dt
        pose = np.array([pose[0] + speed * np.cos(heading) * dt, pose[1] + speed * np.sin(heading) * dt,
                         wrap_angle(pose[2] + yaw_rate * dt)])
    return times, poses


def run_filter(blackout=(8.0, 10.0), drop_fraction=0.3, seed=0):
    rng = np.random.default_rng(seed)
    dt = 0.02
    speed, yaw_rate = 0.2, 0.5
    times, poses = drive_circle(dt=dt, speed=speed, yaw_rate=yaw_rate)
    ekf = RobotEKF()
    dead_reckoning = poses[0].copy()
    errors, odometry_errors, traces = [], [], []
    for i, time in enumerate(times):
        measured_speed = speed * 1.03 + rng.normal(0, 0.005)
        measured_yaw_rate = yaw_rate + 0.02 + rng.normal(0, 0.01)
        ekf.predict(measured_speed, measured_yaw_rate, dt)
        heading = dead_reckoning[2] + 0.5 * measured_yaw_rate * dt
        dead_reckoning = dead_reckoning + np.array([measured_speed * np.cos(heading) * dt,
                                                    measured_speed * np.sin(heading) * dt, measured_yaw_rate * dt])
        in_blackout = blackout[0] <= time < blackout[1]
        if i % 5 == 0 and not in_blackout and rng.random() > drop_fraction:
            tag = poses[i] + np.array([rng.normal(0, 0.01), rng.normal(0, 0.01), rng.normal(0, 0.05)])
            ekf.update(tag)
        if ekf.initialized:
            errors.append(np.hypot(*(ekf.pose[:2] - poses[i, :2])))
            traces.append((time, np.trace(ekf.covariance[:2, :2])))
        odometry_errors.append(np.hypot(*(dead_reckoning[:2] - poses[i, :2])))
    return np.array(errors), np.array(odometry_errors), traces, ekf, poses


def test_tracks_through_dropped_frames_and_a_blackout():
    errors, odometry_errors, traces, ekf, poses = run_filter()
    assert np.sqrt(np.mean(errors ** 2)) < 0.012
    assert errors.max() < 0.04
    assert odometry_errors[-1] > 5 * errors[-1]
    assert abs(wrap_angle(ekf.pose[2] - poses[-1, 2])) < 0.06


def test_covariance_grows_during_blackout():
    _, _, traces, _, _ = run_filter(blackout=(8.0, 10.0), drop_fraction=0.0)
    inside = [trace for time, trace in traces if 8.0 <= time < 10.0]
    assert all(later >= earlier for earlier, later in zip(inside, inside[1:]))
    assert inside[-1] > 3 * inside[0]


def test_rejects_one_outlier_then_accepts_a_real_jump():
    ekf = RobotEKF()
    ekf.reset([0.0, 0.0, 0.0])
    for _ in range(10):
        ekf.predict(0.0, 0.0, 0.05)
        ekf.update([0.0, 0.0, 0.0])
    assert not ekf.update([1.0, 0.5, 0.0])
    assert np.hypot(*ekf.pose[:2]) < 1e-6
    accepted = [ekf.update([1.0, 0.5, 2.0]) for _ in range(ekf.max_rejections)]
    assert accepted[-1]
    assert np.allclose(ekf.pose, [1.0, 0.5, 2.0])


def test_heading_wraps_the_short_way():
    ekf = RobotEKF()
    ekf.reset([0.0, 0.0, np.pi - 0.02])
    ekf.covariance = np.diag([1e-4, 1e-4, 0.05 ** 2])
    ekf.update([0.0, 0.0, -np.pi + 0.02])
    assert abs(abs(ekf.pose[2]) - np.pi) < 0.02


def test_first_tag_initializes():
    ekf = RobotEKF()
    ekf.predict(0.2, 0.1, 0.05)
    assert not ekf.initialized
    ekf.update([0.3, -0.2, 1.0])
    assert ekf.initialized
    assert np.allclose(ekf.pose, [0.3, -0.2, 1.0])
