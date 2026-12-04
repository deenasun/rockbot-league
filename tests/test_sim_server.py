import inspect
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from rockbot_core.field import CHUNK_SIZE, WAYPOINT_DT
from rockbot_core.planners.interface import Planner
from rockbot_core.runner import Pilot
from rockbot_core.sim.server import (
    RAW_ROOT,
    REPOSITORY,
    RUNS_ROOT,
    SAMPLE_COUNT,
    Simulation,
    make_server,
)


class FanPlanner(Planner):
    """A stand-in for the flow planner. Its plan goes straight, and its samples bend to either side."""

    name = "fan"

    def chunk(self, state, bend):
        x, y, heading = state.robot
        poses = []
        for _ in range(CHUNK_SIZE):
            heading += bend * WAYPOINT_DT
            x, y = x + 0.04 * np.cos(heading), y + 0.04 * np.sin(heading)
            poses.append([x, y, heading])
        return np.array(poses)

    def plan(self, state):
        return self.chunk(state, 0.0)

    def plan_samples(self, state, count):
        return np.array([self.chunk(state, bend) for bend in np.linspace(-1.0, 1.0, count)])


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    folder = tmp_path_factory.mktemp("server")
    simulation = Simulation(
        "kickoff", 0, size=(320, 240), raw_root=folder / "raw", runs_root=folder / "runs"
    )
    http = make_server(simulation, port=0)
    simulation.start()
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{http.server_address[1]}", folder, simulation
    http.shutdown()
    simulation.stop()
    http.server_close()


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=10) as response:
        body = response.read()
        return json.loads(body) if response.headers["Content-Type"] == "application/json" else body


def post(base, path, body):
    request = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def wait_for(base, condition, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = get(base, "/state")
        if condition(state):
            return state
        time.sleep(0.05)
    raise AssertionError("condition never held")


def test_default_folders_are_in_the_repo_wherever_the_server_starts(tmp_path):
    assert (REPOSITORY / "pyproject.toml").exists()
    assert RAW_ROOT == REPOSITORY / "data" / "raw" and RUNS_ROOT == REPOSITORY / "runs"
    defaults = inspect.signature(Simulation).parameters
    assert defaults["raw_root"].default == RAW_ROOT and defaults["runs_root"].default == RUNS_ROOT
    script = "from rockbot_core.sim import server; print(server.RAW_ROOT); print(server.RUNS_ROOT)"
    printed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout.split()
    assert printed == [str(RAW_ROOT), str(RUNS_ROOT)]


def test_info_lists_scenes_cameras_and_modes(server):
    base, _, _ = server
    info = get(base, "/info")
    assert info["scenes"][:5] == ["kickoff", "facing_away", "wrong_side", "defender", "corner"]
    assert "overhead" in info["cameras"] and "chase" in info["cameras"]
    assert info["modes"] == ["drive", "autopilot", "policy"]
    assert info["control_dt"] == 0.05


def test_state_has_every_field_and_the_clock_runs(server):
    base, _, _ = server
    first = get(base, "/state")
    for key in (
        "time",
        "scene",
        "seed",
        "mode",
        "checkpoint",
        "paused",
        "recording",
        "scored",
        "robot",
        "robot_velocity",
        "ball",
        "ball_velocity",
        "defender",
        "command",
        "plan",
        "samples",
        "field",
    ):
        assert key in first
    assert first["checkpoint"] is None
    assert wait_for(base, lambda state: state["time"] > first["time"] + 0.2)


def test_frames_are_jpegs_and_bad_cameras_are_refused(server):
    base, _, _ = server
    for camera in ("overhead", "chase"):
        assert get(base, f"/frame?camera={camera}&width=160&height=120")[:2] == b"\xff\xd8"
    with pytest.raises(urllib.error.HTTPError) as error:
        get(base, "/frame?camera=ceiling")
    assert error.value.code == 400


def test_drive_commands_are_clamped_and_time_out(server):
    base, _, _ = server
    assert post(base, "/reset", {"scene": "kickoff", "seed": 1})[0] == 200
    status, reply = post(base, "/cmd", {"linear": 1.0, "angular": -9.0})
    assert status == 200 and reply["command"] == [0.22, -2.84]
    post(base, "/cmd", {"linear": 0.15, "angular": 0.0})
    moving = wait_for(base, lambda state: state["robot_velocity"][0] > 0.1)
    assert moving["command"][0] == pytest.approx(0.15)
    stopped = wait_for(base, lambda state: state["command"] == [0.0, 0.0])
    assert stopped["time"] - moving["time"] < 1.0


def test_pause_freezes_the_clock_and_step_advances_it(server):
    base, _, _ = server
    post(base, "/pause", {"paused": True})
    frozen = get(base, "/state")["time"]
    time.sleep(0.2)
    assert get(base, "/state")["time"] == frozen
    status, reply = post(base, "/step", {})
    assert status == 200 and reply["time"] == pytest.approx(frozen + 0.05)
    post(base, "/pause", {"paused": False})
    assert post(base, "/step", {})[0] == 400


def test_autopilot_records_from_partway_through_a_run_with_its_clock_at_zero(server):
    base, folder, _ = server
    post(base, "/reset", {"scene": "kickoff", "seed": 2})
    status, reply = post(base, "/mode", {"mode": "autopilot", "checkpoint": "ignored.pt"})
    assert status == 200 and reply["checkpoint"] is None
    assert post(base, "/speed", {"factor": 4.0})[0] == 200
    started = wait_for(base, lambda state: state["time"] > 0.5)
    assert started["checkpoint"] is None
    status, reply = post(base, "/record", {"on": True})
    assert status == 200 and reply["recording"]
    planned = wait_for(base, lambda state: state["plan"] is not None)
    assert np.array(planned["plan"]).shape == (8, 3)
    assert post(base, "/cmd", {"linear": 0.1})[0] == 400
    wait_for(base, lambda state: state["scored"] and not state["recording"], timeout=90)
    episode = folder / "raw" / "teleop" / "kickoff" / "episode_0000"
    meta = json.loads((episode / "meta.json").read_text())
    assert meta["success"] and meta["planner"] == "scripted"
    assert (episode / "overhead.mp4").exists()
    times = np.load(episode / "states.npz")["time"]
    assert times[0] == 0.0
    np.testing.assert_allclose(np.diff(times), 0.05, atol=1e-9)
    assert meta["score_time"] == pytest.approx(times[meta["scored_index"]])
    assert meta["duration"] == pytest.approx(times[-1])
    assert json.loads((episode / "trajectory.json").read_text())["time"][0] == 0.0
    post(base, "/speed", {"factor": 1.0})
    assert post(base, "/mode", {"mode": "drive"})[0] == 200


def test_bad_requests_get_a_400_with_a_reason(server):
    base, _, _ = server
    for path, body in (
        ("/reset", {"scene": "penalty"}),
        ("/mode", {"mode": "fly"}),
        ("/mode", {"mode": "policy", "checkpoint": "runs/missing"}),
        ("/speed", {"factor": 0}),
    ):
        status, reply = post(base, path, body)
        assert status == 400 and not reply["ok"] and reply["error"]


def test_policy_mode_reports_the_checkpoint_and_the_planner_samples(server):
    base, _, simulation = server
    post(base, "/reset", {"scene": "wrong_side", "seed": 0})
    reply = simulation.call(simulation.use_pilot, "policy", Pilot(FanPlanner()), "fan.pt")
    assert reply["checkpoint"] == "fan.pt"
    state = wait_for(base, lambda state: state["samples"] is not None and state["plan"] is not None)
    assert state["mode"] == "policy" and state["checkpoint"] == "fan.pt"
    assert np.array(state["samples"]).shape == (SAMPLE_COUNT, CHUNK_SIZE, 3)
    assert get(base, "/frame?camera=overhead&width=320&height=240")[:2] == b"\xff\xd8"
    assert post(base, "/mode", {"mode": "drive"})[0] == 200
    state = get(base, "/state")
    assert state["samples"] is None and state["checkpoint"] is None
