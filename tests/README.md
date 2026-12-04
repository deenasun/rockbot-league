# Tests

Run `pytest -q` in the project `.venv` to test the core: perception, estimation, planning, navigation, recording, the toy demo and the ROS adapters. Lint with `ruff check src tests ros2_ws/src/rockbot_ros`.

The simulation and training tests need MuJoCo, PyTorch and Zarr. `conftest.py` skips those test files when the packages are missing. To run everything, use the uv environment from [the simulation guide](../docs/simulation-and-training.md):

```bash
uv sync --extra dev --extra offline
uv run pytest -q
```

The full run takes several minutes; `test_scripted.py` alone drives 100 simulated attempts in `kinematic_world.py`, a fast stand-in for the MuJoCo world.

`test_ros_contracts.py` runs the ROS nodes against the small fake ROS graph in `fake_ros/`. It checks message conversion, callbacks, bounded prediction and the preview and stop behavior. It does not test DDS, the generated message layout, TF or a ROS build. On the lab workstation, build and source `ros2_ws`, then run `pytest tests/test_ros_integration.py tests/test_ros_capture.py -q`. Those tests use the real ROS modules and generated messages and are skipped when ROS is unavailable. Rebuild the messages after changing `GameState.msg`.

Placeholder checkpoints and short training runs check that the code runs and that files are compatible. They do not measure how well a trained planner drives.
