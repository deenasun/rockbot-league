import numpy as np

from rockbot.field import CHUNK_SIZE, CONTROL_DT, FIELD_WIDTH, MAX_ANGULAR, WAYPOINT_DT, FieldState, wrap_angle
from rockbot.motion.diff_drive import MAX_WHEEL_SPEED, body_twist, saturate, unicycle_step, wheel_speeds
from rockbot.motion.feasibility import check_chunk, depths, scan_points
from rockbot.motion.kanayama import KanayamaTracker
from rockbot.planners.interface import Planner
from rockbot.runner import Pilot


def circle(time, radius=0.4, speed=0.15):
    angle = speed / radius * time
    return np.array([radius * np.sin(angle), -radius * np.cos(angle), wrap_angle(angle)])


def figure_eight(time, size=0.5, period=30.0):
    rate = 2 * np.pi / period
    x = size * np.sin(rate * time)
    y = size / 2 * np.sin(2 * rate * time)
    heading = np.arctan2(size * rate * np.cos(2 * rate * time), size * rate * np.cos(rate * time))
    return np.array([x, y, heading])


class ReferencePlanner(Planner):
    """Hands out the next CHUNK_SIZE poses of a reference trajectory, the way a planner would."""
    name = "reference"

    def __init__(self, trajectory):
        self.trajectory = trajectory

    def plan(self, state):
        return np.array([self.trajectory(state.time + (k + 1) * WAYPOINT_DT) for k in range(CHUNK_SIZE)])


def track(trajectory, duration, use_feasibility=False):
    """Drives an exact unicycle with Pilot (replanning every PLAN_DT) and returns the position error at each step."""
    pilot = Pilot(ReferencePlanner(trajectory), use_feasibility=use_feasibility)
    pilot.reset()
    pose = trajectory(0.0)
    command = np.zeros(2)
    errors = []
    for step in range(int(round(duration / CONTROL_DT))):
        time = step * CONTROL_DT
        state = FieldState(time, pose.copy(), command.copy(), np.array([5.0, 5.0]), np.zeros(2))
        command = np.array(pilot.act(state)[0])
        pose = unicycle_step(pose, command[0], command[1], CONTROL_DT)
        errors.append(np.hypot(*(pose[:2] - trajectory(time + CONTROL_DT)[:2])))
    return np.array(errors)


def test_wheel_speeds_round_trip():
    for linear, angular in [(0.1, 0.0), (0.0, 2.0), (-0.15, 1.3), (0.22, -0.5)]:
        left, right = wheel_speeds(linear, angular)
        assert np.allclose(body_twist(left, right), (linear, angular))
    left, right = wheel_speeds(0.0, 1.0)
    assert np.isclose(left, -right)


def test_saturation_keeps_curvature():
    rng = np.random.default_rng(0)
    for _ in range(200):
        linear, angular = rng.uniform(-0.6, 0.6), rng.uniform(-8.0, 8.0)
        saturated_linear, saturated_angular = saturate(linear, angular)
        left, right = wheel_speeds(saturated_linear, saturated_angular)
        assert max(abs(left), abs(right)) <= MAX_WHEEL_SPEED + 1e-9
        assert abs(saturated_angular) <= MAX_ANGULAR + 1e-9
        assert np.isclose(saturated_linear * angular, saturated_angular * linear)
        assert np.sign(saturated_linear) == np.sign(linear)
    assert saturate(0.1, 0.5) == (0.1, 0.5)


def test_kanayama_converges_from_an_offset():
    times = np.arange(0.0, 20.0, WAYPOINT_DT)
    reference = np.array([circle(time) for time in times])
    tracker = KanayamaTracker()
    tracker.set_chunk(reference[0], reference[1:], 0.0)
    pose = reference[0] + np.array([0.03, -0.03, 0.3])
    errors = []
    for step in range(int(round(15.0 / CONTROL_DT))):
        linear, angular = tracker.command(pose, step * CONTROL_DT)
        pose = unicycle_step(pose, linear, angular, CONTROL_DT)
        errors.append(np.hypot(*(pose[:2] - circle((step + 1) * CONTROL_DT)[:2])))
    assert max(errors[int(5.0 / CONTROL_DT):]) < 0.005


def test_pilot_tracks_circle():
    errors = track(circle, 20.0)
    assert errors.max() < 0.03
    assert errors[int(2.0 / CONTROL_DT):].mean() < 0.01


def test_pilot_tracks_figure_eight():
    errors = track(figure_eight, 30.0, use_feasibility=True)
    assert errors.max() < 0.03
    assert errors[int(2.0 / CONTROL_DT):].mean() < 0.01


def test_tracker_turns_in_place():
    tracker = KanayamaTracker()
    start = np.array([0.2, -0.1, 0.0])
    waypoints = np.array([[0.2, -0.1, 0.5 * (k + 1)] for k in range(CHUNK_SIZE)])
    tracker.set_chunk(start, waypoints, 0.0)
    pose = start.copy()
    for step in range(int(round(2.5 / CONTROL_DT))):
        linear, angular = tracker.command(pose, step * CONTROL_DT)
        pose = unicycle_step(pose, linear, angular, CONTROL_DT)
    assert np.hypot(*(pose[:2] - start[:2])) < 0.005
    assert abs(wrap_angle(pose[2] - wrap_angle(4.0))) < 0.05


def test_feasibility_cuts_chunk_at_wall():
    start = np.array([0.0, 0.40, np.pi / 2])
    waypoints = np.array([[0.0, 0.40 + 0.05 * (k + 1), np.pi / 2] for k in range(CHUNK_SIZE)])
    checked, cut = check_chunk(start, waypoints)
    assert 0 < cut < CHUNK_SIZE
    assert np.all(checked[cut:] == waypoints[cut - 1])
    for pose in checked:
        assert depths(pose)[0] == 0.0
    assert depths(waypoints[cut])[0] > 0.0


def test_feasibility_limits_speed_and_turn_rate():
    start = np.array([0.0, 0.0, 0.0])
    fast = np.array([[0.05 * (k + 1), 0.0, 0.0] for k in range(CHUNK_SIZE)])
    fast[3:, 0] += 0.2
    assert check_chunk(start, fast)[1] == 3
    spin = np.array([[0.0, 0.0, 0.5 * (k + 1)] for k in range(CHUNK_SIZE)])
    spin[5:, 2] += 1.0
    assert check_chunk(start, spin)[1] == 5


def test_feasibility_avoids_defender():
    start = np.array([-0.5, 0.0, 0.0])
    waypoints = np.array([[-0.5 + 0.05 * (k + 1), 0.0, 0.0] for k in range(CHUNK_SIZE)])
    assert check_chunk(start, waypoints, defender=np.array([0.0, 0.3, np.pi]))[1] == CHUNK_SIZE
    checked, cut = check_chunk(start, waypoints, defender=np.array([-0.05, 0.0, np.pi]))
    assert cut < CHUNK_SIZE
    assert np.all(checked[cut:] == checked[max(cut - 1, 0)])


def test_feasibility_uses_real_footprint():
    """Parallel to a wall the Burger is only 0.089 m wide from its axle, so a run 0.105 m off the wall is fine."""
    y = FIELD_WIDTH / 2 - 0.105
    start = np.array([-0.5, y, 0.0])
    along_wall = np.array([[-0.5 + 0.04 * (k + 1), y, 0.0] for k in range(CHUNK_SIZE)])
    assert check_chunk(start, along_wall)[1] == CHUNK_SIZE
    turn_into_wall = np.array([[-0.5, y, 0.25 * (k + 1)] for k in range(CHUNK_SIZE)])
    assert check_chunk(start, turn_into_wall)[1] < CHUNK_SIZE


def test_feasibility_lets_robot_leave_a_margin():
    start = np.array([0.0, FIELD_WIDTH / 2 - 0.09, -np.pi / 2])
    assert depths(start)[0] > 0.0
    waypoints = np.array([[0.0, start[1] - 0.04 * (k + 1), -np.pi / 2] for k in range(CHUNK_SIZE)])
    assert check_chunk(start, waypoints)[1] == CHUNK_SIZE


def test_scan_points_and_lidar_check():
    ranges = np.full(360, np.inf)
    ranges[0] = 0.5
    ranges[90] = 0.3
    points = scan_points(np.array([0.1, 0.2, np.pi / 2]), ranges)
    assert np.allclose(points, [[0.1, 0.2 - 0.032 + 0.5], [0.1 - 0.3, 0.2 - 0.032]])
    start = np.array([0.0, 0.0, 0.0])
    waypoints = np.array([[0.05 * (k + 1), 0.0, 0.0] for k in range(CHUNK_SIZE)])
    assert check_chunk(start, waypoints, scan_points=np.array([[0.3, 0.0]]))[1] < CHUNK_SIZE
    assert check_chunk(start, waypoints, scan_points=np.array([[0.3, 0.4]]))[1] == CHUNK_SIZE

