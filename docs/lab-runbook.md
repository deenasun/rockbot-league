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
.venv/bin/python -m pytest tests/test_ros_integration.py -q
```

The setup script creates a `.venv` virtual environment using the workstation's `/usr/bin/python3`. The `--system-site-packages` option lets it use the ROS libraries already installed on that machine. The build script then uses the copy of `colcon`, the ROS build tool, installed in this venv.

The project expects the lab installation to provide ROS, `cv_bridge` for converting images, `tf2_ros` for coordinate transforms, the ROS message generators and the `usb_cam` camera driver.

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

## Set up and calibrate the overhead camera

Plug the C922 into the workstation and position the tripod so the image includes all four field tags, the robot tag, the ball and both goal patches. Reduce the field size if the camera cannot see everything. Set the camera device and image resolution in `config/overhead_camera.yaml`, then start the driver:

```bash
ros2 run usb_cam usb_cam_node_exe --ros-args \
  --params-file "$PWD/config/overhead_camera.yaml" -r __ns:=/overhead
```

Use RViz, the ROS visualization tool, to inspect `/overhead/image_raw`. Confirm that this is the overhead view; camera topics named after a robot's fruit name usually come from its onboard camera. If the driver executable differs on this workstation, list the available ones with `ros2 pkg executables usb_cam`. If the camera does not support `mjpeg2rgb`, choose a supported pixel format in the settings file.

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
- The ArUco tag IDs and dictionary, which identifies the set of printed patterns. The default is `DICT_5X5_250`; check that your tags use it.
- The robot tag's height, its forward and sideways offset from the base center, and its mounting angle, `mounting_yaw`.
- The ball radius and color limits. HSV describes hue, saturation and brightness; the area and circularity thresholds help reject colored shapes that are unlikely to be the ball.
- A distinct color for two patches placed **on the floor** at the goal opening.
- The allowed goal width and the robot's footprint: the area it occupies, including its bumper.

The tracker treats the decoded tag's top edge as the forward direction, then applies `mounting_yaw`. Rotate the robot in place to check that the reported heading matches its actual direction. Field positions use meters. The +x direction points toward the scoring end, +y points left when facing +x, and heading increases counterclockwise. The tracker orders the goal posts by y, and the planner scores toward +x. Place the goal line slightly inside the field so the ball can cross fully while the robot stays within the boundary.

For each image, the tracker uses the four field tags to find a **homography**, a mapping from image pixels to positions on the flat field. It also estimates the camera's position and corrects for the robot tag and ball being above the floor. This assumes a flat field, a horizontal robot tag and correctly measured heights. Check the reported positions at several places on the field. All four corner tags must be visible, and missing or ambiguous color detections cause the tracker to report an invalid state.

## Preview before enabling motion

Start the project without sending movement commands to the robot:

```bash
ros2 launch rockbot_ros bringup.launch.py \
  config:="$PWD/config/field.local.yaml" \
  image_topic:=/overhead/image_raw scan_topic:=/scan cmd_vel_topic:=/cmd_vel \
  robot_name:=YOUR_ROBOT output_dir:="$PWD/data/episodes"
```

Inspect `/rockbot/state` for the measured positions and `/rockbot/trajectory` for the planned path. `/rockbot/planner_status` and `/rockbot/navigation_status` explain what the planner and navigator are doing. `/rockbot/candidate_cmd_vel` shows the commands the navigator would send. Compare the reported positions and headings with measurements before relying on them.

Cover a tag or the ball and check that the candidate command becomes zero. Also stop the camera or scan stream in a controlled check. The input watchdog, which checks that new sensor data is arriving, should stop the navigator's output.

In preview mode, the navigator publishes nothing to the robot's `cmd_vel` topic, including zero commands. This lets you use manual teleoperation while recording data, but the navigator does not check or block those manual commands. Project planning uses the `field` coordinate frame. It does not connect that frame to ROS's `odom` or `map` frames or to the Nav2 navigation stack.

## Try movement and ball contact

Start in open space using the default limits of 0.12 m/s forward speed and 1.2 rad/s turn rate. Stop teleop, Nav2 and any other program sending `cmd_vel` commands so only this navigator controls the robot. Then restart the project with movement enabled:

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
