from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    robot = LaunchConfiguration("robot")
    planner = LaunchConfiguration("planner")
    checkpoint = LaunchConfiguration("checkpoint")
    seed = LaunchConfiguration("seed")
    video_device = LaunchConfiguration("video_device")

    arguments = [
        DeclareLaunchArgument("robot", default_value="",
                              description="Your TurtleBot name, e.g. apple, only if its topics are under /apple/"),
        DeclareLaunchArgument("planner", default_value="scripted", description="scripted, flow or mse"),
        DeclareLaunchArgument("checkpoint", default_value="none",
                              description="Run folder or .pt file for the flow and mse planners"),
        DeclareLaunchArgument("seed", default_value="0", description="Seed for the flow planner's samples"),
        DeclareLaunchArgument("video_device", default_value="/dev/video0", description="The overhead C922"),
    ]

    # the robot's own topics (odom, imu, scan, cmd_vel) sit under /<robot> on some robots, at the root on others
    robot_name = {"robot_name": ParameterValue(robot, value_type=str)}

    # the overhead C922 plugs into the workstation, so usb_cam runs here, not on the robot as in Lab 4
    overhead_camera = Node(
        package="usb_cam",
        executable="usb_cam_node_exe",
        name="overhead_camera",
        output="screen",
        parameters=[{
            "video_device": video_device,
            "framerate": 30.0,
            "io_method": "mmap",
            "camera_name": "overhead",
            "frame_id": "overhead",
            "pixel_format": "yuyv2rgb",
            "image_width": 1280,
            "image_height": 720,
            "camera_info_url": "package://rockbot_ros/config/overhead_camera.yaml",
        }],
        remappings=[
            ("image_raw", "/overhead/image_raw"),
            ("camera_info", "/overhead/camera_info"),
        ],
    )

    field_tracker = Node(
        package="rockbot_ros",
        executable="field_tracker",
        name="field_tracker",
        output="screen",
    )

    state_estimator = Node(
        package="rockbot_ros",
        executable="state_estimator",
        name="state_estimator",
        output="screen",
        parameters=[robot_name],
    )

    planner_node = Node(
        package="rockbot_ros",
        executable="planner_node",
        name="planner_node",
        output="screen",
        parameters=[{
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
        parameters=[robot_name],
    )

    tracker = Node(
        package="rockbot_ros",
        executable="tracker_node",
        name="tracker_node",
        output="screen",
        parameters=[robot_name],
    )

    referee = Node(
        package="rockbot_ros",
        executable="referee_node",
        name="referee_node",
        output="screen",
    )

    return LaunchDescription(arguments + [
        overhead_camera,
        field_tracker,
        state_estimator,
        planner_node,
        feasibility,
        tracker,
        referee,
    ])
