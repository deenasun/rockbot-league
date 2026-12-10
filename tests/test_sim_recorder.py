import json

import imageio_ffmpeg
import numpy as np
import pytest

from rockbot_core.field import BALL_RADIUS, CHUNK_SIZE, CONTROL_DT, WAYPOINT_DT
from rockbot_core.planners.interface import Planner
from rockbot_core.runner import run_episode
from rockbot_core.sim.recorder import RAW_ROOT, REPOSITORY, Recorder
from rockbot_core.sim.world import World

SIZE = (192, 144)


class StraightPlanner(Planner):
    """Plan straight ahead at 0.15 m/s. From close in, that is enough to push the ball into the goal."""

    name = "straight"

    def plan(self, state):
        x, y, heading = state.robot
        ahead = 0.15 * WAYPOINT_DT * np.arange(1, CHUNK_SIZE + 1)
        return np.stack(
            [
                x + ahead * np.cos(heading),
                y + ahead * np.sin(heading),
                np.full(CHUNK_SIZE, heading),
            ],
            1,
        )


def straight_episode(world, on_step=None):
    world.place((0.55, 0.0, 0.0), (0.66, 0.0))
    return run_episode(world, StraightPlanner(), max_time=10.0, on_step=on_step)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    world = World("kickoff", 0, cameras=("overhead", "chase"), render_size=SIZE)
    root = tmp_path_factory.mktemp("raw")
    recorder = Recorder(world, "test", planner="straight", root=root)
    result = straight_episode(world, recorder.on_step)
    folder = recorder.finish(result)
    yield world, result, folder
    world.close()


def test_raw_episodes_go_under_the_repo_by_default():
    assert (REPOSITORY / "pyproject.toml").exists()
    assert RAW_ROOT == REPOSITORY / "data" / "raw"


def test_the_folder_holds_every_file(recorded):
    _, _, folder = recorded
    assert folder.parts[-3:] == ("test", "kickoff", "episode_0000")
    for name in ("meta.json", "states.npz", "trajectory.json", "overhead.mp4", "chase.mp4"):
        assert (folder / name).stat().st_size > 0


def test_states_have_one_row_per_control_step(recorded):
    _, result, folder = recorded
    states = np.load(folder / "states.npz")
    rows = result["steps"] + 1
    shapes = {
        "time": (rows,),
        "robot": (rows, 3),
        "robot_velocity": (rows, 2),
        "ball": (rows, 2),
        "ball_velocity": (rows, 2),
        "defender": (rows, 3),
        "command": (rows, 2),
        "plan": (rows, CHUNK_SIZE, 3),
        "odom": (rows, 3),
        "imu": (rows, 3),
        "wheel_positions": (rows, 2),
        "scan": (rows, 360),
    }
    for key, shape in shapes.items():
        assert states[key].shape == shape, key
    assert states["scan"].dtype == np.float16
    np.testing.assert_allclose(np.diff(states["time"]), CONTROL_DT)
    assert states["time"][0] == 0.0
    assert np.isnan(states["defender"]).all()
    assert np.all(states["command"][-1] == 0.0) and states["command"][0, 0] > 0.0
    assert np.isfinite(states["plan"][:-1]).all()


def test_an_episode_from_a_reset_keeps_the_world_clock_exactly(recorded):
    _, result, folder = recorded
    times = np.load(folder / "states.npz")["time"]
    world_clock = np.array([step * CONTROL_DT for step in range(result["steps"] + 1)])
    assert times.tobytes() == world_clock.tobytes()


def test_every_video_has_one_frame_per_row(recorded):
    _, result, folder = recorded
    for camera in ("overhead", "chase"):
        frames, _ = imageio_ffmpeg.count_frames_and_secs(str(folder / f"{camera}.mp4"))
        assert frames == result["steps"] + 1


def test_meta_and_trajectory_describe_the_episode(recorded):
    _, result, folder = recorded
    meta = json.loads((folder / "meta.json").read_text())
    states = np.load(folder / "states.npz")
    assert meta["success"] and meta["planner"] == "straight" and meta["collection"] == "test"
    assert meta["score_time"] == pytest.approx(result["score_time"])
    assert (
        states["ball"][meta["scored_index"], 0] >= 1.0 + BALL_RADIUS - 1e-9
        and states["ball"][meta["scored_index"] - 1, 0] < 1.0 + BALL_RADIUS
    )
    assert (
        meta["video_size"] == list(SIZE)
        and meta["cameras"] == ["overhead", "chase"]
        and meta["fps"] == 20
    )
    np.testing.assert_allclose(meta["initial"]["robot"], states["robot"][0], atol=1e-4)
    assert meta["initial"]["defender"] is None
    trajectory = json.loads((folder / "trajectory.json").read_text())
    assert sorted(trajectory) == ["ball", "command", "defender", "robot", "time"]
    assert (
        len(trajectory["time"]) == (len(states["time"]) + 1) // 2 and trajectory["defender"] is None
    )


def test_recording_does_not_change_the_physics(recorded):
    _, _, folder = recorded
    # a fresh world, not the recorded one run again: its noise generator has moved on, and the estimator blends the noisy IMU into the robot's pose
    fresh = World("kickoff", 0, cameras=(), render_size=SIZE)
    straight_episode(fresh)
    np.testing.assert_array_equal(fresh.state().robot, np.load(folder / "states.npz")["robot"][-1])
    fresh.close()


def test_a_recording_started_partway_through_a_run_starts_its_clock_at_zero(tmp_path):
    world = World("kickoff", 0, cameras=(), render_size=SIZE)
    world.place((0.40, 0.0, 0.0), (0.51, 0.0))
    for _ in range(30):
        world.step(0.15, 0.0)
    recorder = Recorder(world, "test", planner="teleop", root=tmp_path, video=False)
    for step in range(200):
        state = world.step(0.15, 0.0)
        recorder.on_step(world, state, (0.15, 0.0), None)
        if world.scored() and step > 0:
            break
    for _ in range(10):
        recorder.on_step(world, world.step(0.0, 0.0), (0.0, 0.0), None)
    folder = recorder.finish()
    world.close()
    times = np.load(folder / "states.npz")["time"]
    assert times[0] == 0.0
    np.testing.assert_allclose(times, np.arange(len(times)) * CONTROL_DT, atol=1e-9)
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["success"] and meta["score_time"] == pytest.approx(times[meta["scored_index"]])
    assert meta["duration"] == pytest.approx(times[-1])
    assert json.loads((folder / "trajectory.json").read_text())["time"][0] == 0.0
