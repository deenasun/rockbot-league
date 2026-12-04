import subprocess
import sys


def test_ros_adapter_contracts_without_dds():
    result = subprocess.run(
        [sys.executable, "tests/ros_flow_checks.py"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
