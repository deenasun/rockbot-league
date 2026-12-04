import subprocess
import sys

import pytest

from rockbot_core.field import MAX_ANGULAR, MAX_LINEAR
from rockbot_core.sim.view import Teleop


def test_keys_step_like_turtlebot3_teleop_key():
    teleop = Teleop()
    for key in "WWWAA":
        teleop.on_key(ord(key))
    assert teleop.linear == pytest.approx(0.03) and teleop.angular == pytest.approx(0.2)
    for key in "XD":
        teleop.on_key(ord(key))
    assert teleop.linear == pytest.approx(0.02) and teleop.angular == pytest.approx(0.1)
    teleop.on_key(ord("S"))
    assert teleop.linear == 0.0 and teleop.angular == 0.0
    for _ in range(100):
        teleop.on_key(ord("W"))
        teleop.on_key(ord("D"))
    assert teleop.linear == pytest.approx(MAX_LINEAR) and teleop.angular == pytest.approx(
        -MAX_ANGULAR
    )
    teleop.on_key(ord("P"))
    assert teleop.autopilot


def test_dry_run_builds_the_world_and_runs_the_loop_without_a_window():
    result = subprocess.run(
        [sys.executable, "-m", "rockbot_core.sim.view", "--dry-run", "--scene", "wrong_side"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "dry run ok" in result.stdout
