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
        "flow_candidates": "16",
        "stuck_recovery": "true",
        "finish_push": "true",
        "steady_speed": "true",
        "side_margin": "false",
        "realign": "true",
        "geometric_approach": "false",
        "corner_push": "false",
        "dribble": "true",
        "plain": "false",
        "no_push_away": "true",
        "see_obstacles": "false",
        "output_dir": "data/episodes",
        "robot_name": "unassigned",
        "front_camera": "false",
        "front_image_topic": "/front/image_raw",
    }
    declarations.extend(DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items())
    shared = {"config_path": LaunchConfiguration("config")}
    remaps = [
        ("image", LaunchConfiguration("image_topic")),
        ("odom", LaunchConfiguration("odom_topic")),
        ("imu", LaunchConfiguration("imu_topic")),
        ("scan", LaunchConfiguration("scan_topic")),
        ("cmd_vel", LaunchConfiguration("cmd_vel_topic")),
        ("front_image", LaunchConfiguration("front_image_topic")),
    ]
    nodes = []
    extras = {
        "state_tracker": {
            "plain": ParameterValue(LaunchConfiguration("plain"), value_type=bool),
            # find the ball in the robot's own front camera too, and trust it close in (see rockbot_core.front_camera)
            "front_camera": ParameterValue(LaunchConfiguration("front_camera"), value_type=bool),
        },
        "planner": {
            "planner_kind": LaunchConfiguration("planner_kind"),
            "checkpoint": LaunchConfiguration("checkpoint"),
            # flow planner only: how many plans to sample and rank, backing off a ball pinned on a post, pushing a held ball all the way in, steady capped speed, and stepping away from a ball beside the robot
            "flow_candidates": ParameterValue(LaunchConfiguration("flow_candidates"), value_type=int),
            "stuck_recovery": ParameterValue(LaunchConfiguration("stuck_recovery"), value_type=bool),
            "finish_push": ParameterValue(LaunchConfiguration("finish_push"), value_type=bool),
            "steady_speed": ParameterValue(LaunchConfiguration("steady_speed"), value_type=bool),
            "side_margin": ParameterValue(LaunchConfiguration("side_margin"), value_type=bool),
            "realign": ParameterValue(LaunchConfiguration("realign"), value_type=bool),
            "geometric_approach": ParameterValue(LaunchConfiguration("geometric_approach"), value_type=bool),
            "corner_push": ParameterValue(LaunchConfiguration("corner_push"), value_type=bool),
            "dribble": ParameterValue(LaunchConfiguration("dribble"), value_type=bool),
            "plain": ParameterValue(LaunchConfiguration("plain"), value_type=bool),
            "no_push_away": ParameterValue(LaunchConfiguration("no_push_away"), value_type=bool),
            # flow planner only, off by default: plan around what the LiDAR sees on the field (a water bottle); off, the planner is the lemon-scores-dec9 one
            "see_obstacles": ParameterValue(LaunchConfiguration("see_obstacles"), value_type=bool),
            "base_frame": LaunchConfiguration("base_frame"),
        },
        "navigator": {
            "base_frame": LaunchConfiguration("base_frame"),
            "see_obstacles": ParameterValue(LaunchConfiguration("see_obstacles"), value_type=bool),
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
