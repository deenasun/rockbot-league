"""Skip the simulation and training tests when their optional dependencies are not installed."""

import importlib.util

OFFLINE_MODULES = {
    "test_policy_training.py": ("torch", "zarr", "tyro"),
    "test_real_dataset.py": ("zarr", "tyro"),
    "test_runlog.py": ("matplotlib", "torch", "imageio_ffmpeg"),
    "test_sim_collect.py": ("mujoco", "imageio_ffmpeg", "tyro"),
    "test_sim_dataset.py": ("zarr", "tyro"),
    "test_sim_model.py": ("mujoco", "PIL"),
    "test_sim_physics.py": ("mujoco",),
    "test_sim_recorder.py": ("mujoco", "imageio_ffmpeg"),
    "test_sim_render.py": ("mujoco",),
    "test_sim_sensors.py": ("mujoco",),
    "test_sim_server.py": ("mujoco", "torch"),
    "test_sim_view.py": ("mujoco",),
}

collect_ignore = [
    name
    for name, modules in OFFLINE_MODULES.items()
    if any(importlib.util.find_spec(module) is None for module in modules)
]
