import os
from glob import glob

from setuptools import find_packages, setup

package_name = "rockbot_ros"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages",
            ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="Jai Sharma",
    maintainer_email="jais@berkeley.edu",
    description="Rockbot League nodes: sim, field tracker, state estimator, planner, feasibility, tracker, referee.",
    license="TODO: License declaration",
    entry_points={
        "console_scripts": [
            "sim_node = rockbot_ros.sim_node:main",
            "field_tracker = rockbot_ros.field_tracker:main",
            "state_estimator = rockbot_ros.state_estimator:main",
            "planner_node = rockbot_ros.planner_node:main",
            "feasibility_node = rockbot_ros.feasibility_node:main",
            "tracker_node = rockbot_ros.tracker_node:main",
            "referee_node = rockbot_ros.referee_node:main",
        ],
    },
)
