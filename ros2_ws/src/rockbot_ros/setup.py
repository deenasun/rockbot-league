from glob import glob

from setuptools import find_packages, setup

setup(
    name="rockbot_ros",
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/rockbot_ros"]),
        ("share/rockbot_ros", ["package.xml"]),
        ("share/rockbot_ros/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Rockbot League team",
    maintainer_email="rockbot@example.com",
    description="ROS adapters for Rockbot League",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "calibration_capture = rockbot_ros.calibration_capture:main",
            "state_tracker = rockbot_ros.state_tracker:main",
            "planner = rockbot_ros.planner:main",
            "navigator = rockbot_ros.navigator:main",
            "recorder = rockbot_ros.recorder:main",
        ]
    },
)
