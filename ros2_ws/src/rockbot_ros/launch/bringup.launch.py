from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    declarations = [
        DeclareLaunchArgument("config", description="Absolute path to calibrated field YAML")
    ]
    defaults = {
        "image_topic": "/overhead/image_raw",
        "odom_topic": "/odom",
        "imu_topic": "/imu",
        "demonstration_source": "auto",
        "scan_topic": "/scan",
        "cmd_vel_topic": "/cmd_vel",
        "base_frame": "base_link",
        "enable_motion": "false",
        "planner_kind": "geometric",
        "checkpoint": "",
        "output_dir": "data/episodes",
        "robot_name": "unassigned",
    }
    declarations.extend(DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items())
    shared = {"config_path": LaunchConfiguration("config")}
    remaps = [
        ("image", LaunchConfiguration("image_topic")),
        ("odom", LaunchConfiguration("odom_topic")),
        ("imu", LaunchConfiguration("imu_topic")),
        ("scan", LaunchConfiguration("scan_topic")),
        ("cmd_vel", LaunchConfiguration("cmd_vel_topic")),
    ]
    nodes = []
    extras = {
        "state_tracker": {},
        "planner": {
            "planner_kind": LaunchConfiguration("planner_kind"),
            "checkpoint": LaunchConfiguration("checkpoint"),
        },
        "navigator": {
            "base_frame": LaunchConfiguration("base_frame"),
            "enable_motion": ParameterValue(LaunchConfiguration("enable_motion"), value_type=bool),
        },
        "recorder": {
            "output_dir": LaunchConfiguration("output_dir"),
            "robot_name": LaunchConfiguration("robot_name"),
            "demonstration_source": LaunchConfiguration("demonstration_source"),
            "enable_motion": ParameterValue(LaunchConfiguration("enable_motion"), value_type=bool),
            "planner_kind": LaunchConfiguration("planner_kind"),
        },
    }
    for executable, parameters in extras.items():
        nodes.append(
            Node(
                package="rockbot_ros",
                executable=executable,
                name=executable,
                namespace="rockbot",
                output="screen",
                parameters=[{**shared, **parameters}],
                remappings=remaps,
            )
        )
    return LaunchDescription(declarations + nodes)
