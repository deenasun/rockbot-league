from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    scene = LaunchConfiguration("scene")
    seed = LaunchConfiguration("seed")
    planner = LaunchConfiguration("planner")
    checkpoint = LaunchConfiguration("checkpoint")
    use_vision = LaunchConfiguration("use_vision")

    arguments = [
        DeclareLaunchArgument("scene", default_value="kickoff",
                              description="kickoff, facing_away, wrong_side, defender or corner"),
        DeclareLaunchArgument("seed", default_value="0", description="Seed for the start and the planner"),
        DeclareLaunchArgument("planner", default_value="scripted", description="scripted, flow or mse"),
        DeclareLaunchArgument("checkpoint", default_value="none",
                              description="Run folder or .pt file for the flow and mse planners"),
        DeclareLaunchArgument("use_vision", default_value="false",
                              description="true: field_tracker and state_estimator on the overhead image"),
    ]

    # every node but the sim runs on the sim's /clock, so a slow render slows everything together
    sim_time = {"use_sim_time": True}

    sim = Node(
        package="rockbot_ros",
        executable="sim_node",
        name="sim_node",
        output="screen",
        parameters=[{
            "scene": ParameterValue(scene, value_type=str),
            "seed": ParameterValue(seed, value_type=int),
            "use_vision": ParameterValue(use_vision, value_type=bool),
        }],
    )

    field_tracker = Node(
        package="rockbot_ros",
        executable="field_tracker",
        name="field_tracker",
        output="screen",
        parameters=[sim_time],
        condition=IfCondition(use_vision),
    )

    state_estimator = Node(
        package="rockbot_ros",
        executable="state_estimator",
        name="state_estimator",
        output="screen",
        parameters=[sim_time],
        condition=IfCondition(use_vision),
    )

    planner_node = Node(
        package="rockbot_ros",
        executable="planner_node",
        name="planner_node",
        output="screen",
        parameters=[sim_time, {
            "planner": ParameterValue(planner, value_type=str),
            "checkpoint": ParameterValue(checkpoint, value_type=str),
            "seed": ParameterValue(seed, value_type=int),
        }],
    )

    feasibility = Node(
        package="rockbot_ros",
        executable="feasibility_node",
        name="feasibility_node",
        output="screen",
        parameters=[sim_time],
    )

    tracker = Node(
        package="rockbot_ros",
        executable="tracker_node",
        name="tracker_node",
        output="screen",
        parameters=[sim_time],
    )

    referee = Node(
        package="rockbot_ros",
        executable="referee_node",
        name="referee_node",
        output="screen",
        parameters=[sim_time, {"reset_sim": True}],
    )

    return LaunchDescription(arguments + [
        sim,
        field_tracker,
        state_estimator,
        planner_node,
        feasibility,
        tracker,
        referee,
    ])
