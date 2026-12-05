# Set up and run the robot

This guide takes you from workstation setup to a first controlled drive. Start the camera and check its measurements before enabling movement.

Run the project's ROS programs, called **nodes**, on the lab workstation inside its preconfigured Distrobox and ROS environment. Use an SSH connection to the TurtleBot only to start its base hardware and, if needed, its onboard camera.

## Prepare the workstation

Copy or clone this repository onto the workstation. Leave out the laptop's `.venv`, recorded data and build output; the workstation needs its own Python environment and build. Run these commands from the repository root in a bash terminal:

```bash
source /opt/ros/turtlebot3_ws/install/setup.bash
echo "$ROS_DISTRO"       # Expect humble
echo "$ROS_DOMAIN_ID"    # Must be the workstation's assigned ID
bash scripts/bootstrap.sh lab
bash scripts/build_ros.sh
source scripts/lab_env.sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_ros_integration.py -q
```

The setup script creates a `.venv` virtual environment using the workstation's `/usr/bin/python3`. The `--system-site-packages` option lets it use the ROS libraries already installed on that machine. The build script then runs `colcon`, the ROS build tool, with the venv's Python, so the built nodes can import `rockbot_core`.

The last command is an optional check that takes a few seconds. It confirms that the built ROS messages convert correctly and that the navigator sends no motion commands while motion is disabled. 

**Gotcha:** on the workstation, start every pytest command with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` (for example `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_ros_integration.py -q`). The workstation virtual environment can see the Python packages ROS installs system-wide. Pytest loads any plugins it finds installed system-wide before it runs tests. ROS plugins such as launch_testing were written for an older version of pytest, so the plugins fail to load and the run stops; however, our tests don't need ROS's plugins -- the variable tells pytest to skip that scan.

The project expects the lab installation to provide ROS, `cv_bridge` for converting images, `tf2_ros` for coordinate transforms and the ROS message generators.

If the lab workstation does not include `usb_cam` (the ROS executable for the overhead camera), install `usb_cam` inside the Distrobox, along with `v4l-utils`, which provides the `v4l2-ctl` tool used below to inspect the camera:

```bash
sudo apt update && sudo apt install ros-humble-usb-cam v4l-utils
ros2 pkg executables usb_cam    # Expect: usb_cam usb_cam_node_exe
```

If `ros2 pkg executables usb_cam` says the package is not found, the driver is not installed. Plugging in a camera does not change this. If the lab rebuilds the Distrobox, install it again.

In each new workstation terminal, enter this repository and run `source scripts/lab_env.sh`. This loads the project environment and sets both `TURTLEBOT_MODEL` and `TURTLEBOT3_MODEL` to `burger`.

## Start the robot's base hardware

Connect to the assigned robot in a separate terminal and start its base:

```bash
# Separate terminal, replacing ROBOT_NAME with the assigned robot.
ssh ROBOT_NAME@ROBOT_NAME
ros2 launch turtlebot3_bringup robot.launch.py
```

Keep that terminal open. The project uses an overhead camera connected to the workstation, so you do not need to start the robot's onboard camera.

Back on the workstation, check the available **topics**, the named streams of ROS messages, and the LiDAR coordinate transform:

```bash
ros2 topic list -t
ros2 topic info /cmd_vel --verbose
ros2 topic info /scan --verbose
ros2 topic echo /scan --once
ros2 run tf2_ros tf2_echo base_link base_scan
```

Replace `base_scan` with the frame name shown in the scan message's `header.frame_id`. A **frame** defines the origin and axes used to describe a position. The navigator needs a transform from the LiDAR frame into `base_link`, the robot's base frame, at the time the scan was taken. ROS's TF system supplies that transform.

The subscriber uses ROS sensor-data settings, which favor recent measurements, and expects a horizontal scan covering nearly 360 degrees. The navigator stops if it cannot obtain the transform, receives unusable or too-close readings, or loses recent sensor data. Keep the robot and workstation clocks synchronized so their timestamps can be compared; timestamps in the future are also rejected.

The tracker also subscribes to `/odom` and `/imu`. It reads the robot's forward speed and turn rate from the odometry twist, which is in the robot's own frame, and the turn rate from the IMU's z axis. Check that both topics are publishing with `ros2 topic echo /odom --once` and `ros2 topic echo /imu --once`. If the robot publishes them under other names, pass `odom_topic:=` and `imu_topic:=` to the launch commands below.

## Set up and calibrate the overhead camera

Plug the C922 into the workstation and position the tripod so the image includes all four field tags, the robot tag, the ball and both goal patches. The planners and the learned model assume a 2.0 m by 1.5 m field, so move the camera rather than shrinking the field if it cannot see everything.

Find the camera's device path, then the image formats it supports:

```bash
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats-ext
```

The first command lists each camera with its device paths. The C922 usually appears with two, such as `/dev/video0` and `/dev/video1`; use the first, since the second carries metadata, not images. The second command lists each pixel format with the resolutions and frame rates the camera supports at it. Copy these values into `config/overhead_camera.yaml`:

| Setting | What to put there |
| --- | --- |
| `video_device` | The device path from `--list-devices`. |
| `pixel_format` | `mjpeg2rgb` if the formats include `MJPG`, which the C922 does. Use `yuyv2rgb` if only `YUYV` is listed. |
| `image_width`, `image_height` | A resolution listed under that format. The C922 works at 640x480. A larger size makes the tags sharper but takes longer to process. |
| `framerate` | A frame rate listed for that resolution. The tracker does not need more than 20. |

Then start the driver:

```bash
ros2 run usb_cam usb_cam_node_exe --ros-args \
  --params-file "$PWD/config/overhead_camera.yaml" -r __ns:=/overhead
```

Check that images are arriving from another terminal:

```bash
ros2 topic hz /overhead/image_raw     # Expect about the configured frame rate
ros2 run rqt_image_view rqt_image_view /overhead/image_raw
```

You can also use RViz, the ROS visualization tool, to inspect `/overhead/image_raw`. Confirm that this is the overhead view; camera topics named after a robot's fruit name usually come from its onboard camera.

The camera calibration tells the tracker how the lens maps points into the image. To measure it, take several images of a checkerboard with known dimensions. Start this project's capture node in a separate terminal. It only needs the camera and Rockbot environment, so you can use it before setting up field tracking or robot localization:

```bash
ros2 run rockbot_ros calibration_capture --ros-args \
  -p image_topic:=/overhead/image_raw \
  -p output_dir:="$PWD/data/calibration"
```

Leave the capture node running. Position the checkerboard and wait for a sharp image in RViz. Then save that view from another terminal with the Rockbot environment loaded:

```bash
ros2 service call /calibration_capture/save std_srvs/srv/Trigger '{}'
```

Repeat for at least eight views, moving the checkerboard across the image and varying its distance and tilt. Each successful call prints the saved PNG's path. The tool rejects missing, old or already-saved frames and creates a new directory for each session.

Stop the capture node with Ctrl-C. Replace `YOUR_CAPTURE_DIRECTORY` below with the directory it printed, then calculate the camera calibration:

```bash
rockbot calibrate data/calibration/YOUR_CAPTURE_DIRECTORY \
  --cols 7 --rows 6 --square 0.025 --output config/field.local.yaml
```

`--cols` and `--rows` count the checkerboard's **inner corners**, and `--square` gives a square's side length in meters. Match these values to your printed board.

The command reports the RMS reprojection error: a measure, in pixels, of how closely the fitted camera model matches the detected checkerboard corners. Use it to assess the fit, then check field positions against tape measurements. A small fitting error does not by itself establish accurate field coordinates. Recalibrate after changing resolution, focus or the lens, and recheck measurements after moving the tripod. The overhead camera needs its own calibration.

Update `config/field.local.yaml` with the measurements and settings for this field:

- The field width and height, and the coordinates of the four corner-tag **centers**, listed in order around the field's edge.
- The ArUco tag IDs and dictionary, which identifies the set of printed patterns. The default is `DICT_4X4_50`, with tag 10 on the robot and tag 11 on the defender, if there is one. Check that your tags use it.
- The robot tag's height, its forward and sideways offset from the base center, and its mounting angle, `mounting_yaw`.
- The ball radius and color limits. HSV describes hue, saturation and brightness; the area and circularity thresholds help reject colored shapes that are unlikely to be the ball.
- A distinct color for two patches placed **on the floor** at the goal opening.
- The allowed goal width and `robot_radius`, a circle around the wheel axle that contains the robot and its ball guide. The navigator uses this circle for LiDAR obstacles; wall, goal and defender checks use the Burger's measured outline in `src/rockbot_core/motion/feasibility.py`.

The tracker treats the decoded tag's top edge as the forward direction, then applies `mounting_yaw`. Rotate the robot in place to check that the reported heading matches its actual direction. Field positions use meters. The +x direction points toward the scoring end, +y points left when facing +x, and heading increases counterclockwise. The tracker orders the goal posts by y, and the planner scores toward +x. The origin is the center of the field. The goal is nominally at x = 1.0 m, between y = -0.2 m and y = 0.2 m, but the tracker uses the post positions it measures. The robot may drive into the goal opening as long as it stays clear of the posts and the back of the goal.

When it starts, the tracker uses the four field tags to find a **homography**, a mapping from image pixels to positions on the flat field. It also estimates the camera's position and corrects for the robot tag and ball being above the floor. This assumes a flat field, a horizontal robot tag and correctly measured heights. Check the reported positions at several places on the field. All four corner tags and both goal patches must be visible when the tracker starts. It then keeps those measurements, so later frames can hide a corner tag or a goal patch. The robot and the ball are tracked separately: losing sight of one does not invalidate the other. If you move the camera or the goal, clear the stored measurements so the tracker measures them again:

```bash
ros2 service call /rockbot/reset_calibration std_srvs/srv/Trigger '{}'
```

## Preview before enabling motion

Start the project without sending movement commands to the robot:

```bash
ros2 launch rockbot_ros bringup.launch.py \
  config:="$PWD/config/field.local.yaml" \
  image_topic:=/overhead/image_raw scan_topic:=/scan cmd_vel_topic:=/cmd_vel \
  robot_name:=YOUR_ROBOT output_dir:="$PWD/data/episodes"
```

Inspect `/rockbot/state` for the measured positions and `/rockbot/trajectory` for the planned path. `/rockbot/planner_status` and `/rockbot/navigation_status` explain what the planner and navigator are doing. `/rockbot/candidate_cmd_vel` shows the commands the navigator would send. Compare the reported positions and headings with measurements before relying on them.

When the camera loses sight of the robot, the estimator predicts the robot's pose from wheel odometry and the IMU for up to 0.75 seconds. It predicts the ball's position from its last velocity for up to 0.4 seconds. Prediction also stops if odometry has not arrived in the last 0.3 seconds. Cover the robot tag, then the ball, and check that the candidate command becomes zero after those times. Covering a corner tag should not interrupt tracking. Also stop the camera or scan stream in a controlled check. The input watchdog, which checks that new sensor data is arriving, should stop the navigator's output.

In preview mode, the navigator publishes nothing to the robot's `cmd_vel` topic, including zero commands. This lets you use manual teleoperation while recording data, but the navigator does not check or block those manual commands. Project planning uses the `field` coordinate frame. It does not connect that frame to ROS's `odom` or `map` frames or to the Nav2 navigation stack.

## Try movement and ball contact

Start in open space using the default limits of 0.22 m/s forward or reverse speed and 2.84 rad/s turn rate. Stop teleop, Nav2 and any other program sending `cmd_vel` commands so only this navigator controls the robot. Then restart the project with movement enabled:

```bash
ros2 launch rockbot_ros bringup.launch.py \
  config:="$PWD/config/field.local.yaml" enable_motion:=true \
  image_topic:=/overhead/image_raw scan_topic:=/scan cmd_vel_topic:=/cmd_vel
```

Use the first command below to stop the robot through the navigator. Use the second to clear that stop when you are ready to resume:

```bash
ros2 service call /rockbot/emergency_stop std_srvs/srv/SetBool '{data: true}'
ros2 service call /rockbot/emergency_stop std_srvs/srv/SetBool '{data: false}'
```

On normal shutdown, the navigator attempts to send a zero command. If the process is killed or the network is lost, it cannot send that command.

Check what LiDAR sees when the robot approaches the ball. If the ball or bumper reaches the height of the laser scan, the navigator treats it as an obstacle and may stop before contact. There is no rule yet that allows contact with a recognized ball. Use measurements from the real setup to decide whether such a rule is needed and how narrowly it should apply. Camera coverage, color thresholds, controller tuning, bumper handling and scoring performance still need lab trials.

For more detail, see the upstream documentation on [ROS Python environments](https://github.com/ros2/ros2_documentation/blob/humble/source/How-To-Guides/Using-Python-Packages.rst), [sensor message delivery settings](https://github.com/ros2/ros2_documentation/blob/humble/source/Concepts/Intermediate/About-Quality-of-Service-Settings.rst), and [special values in LiDAR readings](https://www.ros.org/reps/rep-0117.html).

To drive with a learned planner, see [data and training](data-and-training.md#try-a-checkpoint-on-the-robot).
