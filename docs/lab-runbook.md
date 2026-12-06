# Lab runbook

This runbook has two parts. **One-time setup** prepares the workstation, the camera and the field; redo a step only when what it covers changes. **Every session** is the checklist to follow each time you drive the robot.

The project's ROS programs (**nodes**) run on the lab workstation, inside its Distrobox. You SSH into the TurtleBot only to start its base hardware.

## One-time setup

### Quick start: `lab_setup.sh`

`scripts/lab_setup.sh` walks you through steps 1 to 5 below and asks before each part. From the repository root, after `source /opt/ros/turtlebot3_ws/install/setup.bash`:

```bash
bash scripts/lab_setup.sh          # every step, in order
bash scripts/lab_setup.sh 3 4      # only the steps you name
```

| Step | What the script does |
| --- | --- |
| 1 Workstation | Runs `bootstrap.sh lab` and `build_ros.sh`, offers the ROS tests, and installs `usb_cam` with `sudo apt` if it's missing. |
| 2 Camera settings | Finds the C922, picks the pixel format, lists the sizes and frame rates it supports, and writes your choices into `config/overhead_camera.yaml`. |
| 3 Calibration | Starts the camera, the capture node and the image viewer. Press Enter to save each checkerboard view and `d` when done. It then asks for the board's size and writes the calibration into `config/field.local.yaml`. |
| 4 Field config | Asks for the corner tag IDs and each tag's distances to its two nearest walls in cm, then works out the coordinates and the diagonals to check with the tape. Then it asks for the robot tag's ID, height, offset and rotation, writes `config/field.local.yaml` and checks that it loads. |

Each question shows the current value in square brackets, such as `[9.0]`. Press Enter to keep it, or type a new value. So if you move one corner tag, rerun `bash scripts/lab_setup.sh 4`, type that tag's two new distances, and press Enter through the rest.

You still place the markers and tune the ball and goal colors ([step 6](#6-ball-and-goal-colors)) yourself. The sections below explain each step in full.

### 1. Workstation

From the repository root, in a bash terminal:

```bash
source /opt/ros/turtlebot3_ws/install/setup.bash
echo "$ROS_DISTRO"       # Expect humble
echo "$ROS_DOMAIN_ID"    # Must be the workstation's assigned ID
bash scripts/bootstrap.sh lab
bash scripts/build_ros.sh
source scripts/lab_env.sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_ros_integration.py -q
```

The last command is an optional test. It checks that our ROS messages work after the build and that the robot doesn't move while motion is turned off.

When you pull new code, rebuild only what changed:

- Changes under `ros2_ws/` (the ROS nodes or `GameState.msg`): run `bash scripts/build_ros.sh` (makes sure to include our custom package `rockbot_core` when building ROS nodes).
- Changes to `pyproject.toml` (new dependencies or commands): run `bash scripts/bootstrap.sh lab`.
- Changes only inside `src/rockbot_core/`: nothing to rerun. The `.venv` uses that folder directly.

**Always build with `scripts/build_ros.sh`, not `colcon build`.** Our ROS nodes import code from `rockbot_core`, which is installed as a package in the project's `.venv`. But a plain `colcon build` sets the nodes up to run with the workstation's own Python, which doesn't look in the `.venv`, so every node fails! The script runs colcon with the `.venv`'s Python instead so the nodes can find `rockbot_core`.

**Gotcha:** start every pytest command on the workstation with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. The venv can see ROS's system-wide Python packages, and pytest tries to load ROS's plugins (such as launch_testing), which fail with the newer pytest. Our tests don't need them.

If `ros2 pkg executables usb_cam` doesn't list `usb_cam_node_exe`, install the camera driver inside the Distrobox. Do this again whenever the lab rebuilds the Distrobox:

```bash
sudo apt update && sudo apt install ros-humble-usb-cam v4l-utils
```

### 2. Overhead camera settings

Plug the C922 into the workstation, then list its device path and supported formats:

```bash
v4l2-ctl --list-devices                        # use the first path listed for the C922
v4l2-ctl -d /dev/video0 --list-formats-ext
```

Copy the values into `config/overhead_camera.yaml`:

| Setting | Value |
| --- | --- |
| `video_device` | The first device path, such as `/dev/video0`. The second path carries metadata, not images. |
| `pixel_format` | `mjpeg2rgb` if `MJPG` is listed (it is on the C922), otherwise `yuyv2rgb`. |
| `image_width`, `image_height` | A listed resolution. 640x480 works. Larger makes tags sharper but slower to process. |
| `framerate` | A listed rate for that resolution. 20 is enough. |

### 3. Camera calibration

Redo this after changing the resolution, focus or lens.

1. Start the camera driver (see [every session, step 3](#3-start-the-camera)).
2. In another terminal, start the capture node:

   ```bash
   ros2 run rockbot_ros calibration_capture --ros-args \
     -p image_topic:=/overhead/image_raw -p output_dir:="$PWD/data/calibration"
   ```

3. Hold a printed checkerboard in view, wait for a sharp image in `rqt_image_view`, and save the frame:

   ```bash
   ros2 service call /calibration_capture/save std_srvs/srv/Trigger '{}'
   ```

   Save about 15 views. Include some with the board touching each edge and each corner of the image, because the field tags sit near the corners and a calibration from central views only can warp them. Change the board's distance and tilt too.
4. Stop the capture node with Ctrl-C and compute the calibration from the folder it printed:

   ```bash
   rockbot calibrate data/calibration/YOUR_CAPTURE_DIRECTORY \
     --cols 7 --rows 6 --square 0.025 --output config/field.local.yaml
   ```

   `--cols` and `--rows` count the board's **inner** corners, and `--square` is one square's side in meters. The command starts from `config/field.yaml` and writes the result to `config/field.local.yaml`, your own config for this field. If that file already exists, add `--config config/field.local.yaml` so your other settings are kept.

The command prints the RMS reprojection error in pixels; under about 1 pixel is usually a good fit. A low error only means the model fits the views you took, so check the result on a frame of the field: `python scripts/color_hsv.py frame.png --check config/field.local.yaml` warns if undistorting warps the image corners. It also doesn't prove field positions are right, so you still check them in [every session, step 4](#4-preview-without-motion).

### 4. Field markers

The field is 2.0 m by 1.5 m, measured between the inside faces of the walls. The planners and the learned model assume this size, so move the camera rather than shrinking the field if it can't see everything.

**Coordinates.** The field's center is (0, 0). Facing the goal, +x points toward the goal and +y points left. The walls are at x = −1.0 and +1.0 and y = −0.75 and +0.75. The goal opening is at x = 1.0, between y = −0.2 and +0.2.

The tracker needs these markers, all in view of the camera:

| Marker | Where it goes |
| --- | --- |
| 4 corner tags | Flat on the floor, one near each corner, inside the walls. You print these. |
| Robot tag | Already on each lab Burger: the wooden plate labeled "AR #N" to the right of the LiDAR. Its ID is N. |
| Defender tag (only with a defender) | The other robot's own "AR #N" plate. |
| Goal patches | Two pieces of solid matte color on the floor, one centered under each goal post. |

The lab robots' plates are ArUco tags from the **5x5** set (OpenCV's `DICT_5X5_50`, IDs 0 to 49). The tracker reads only one set, so the corner tags must come from the same set. The example config uses IDs 0 to 3. A robot whose plate shares an ID with a corner tag (AR #0 to #3) would be read as a corner, so keep such robots out of view or choose other corner IDs.

**Printing corner tags.** Use any ArUco generator, such as chev.me/arucogen: choose the 5x5 dictionary (50 markers), enter the ID, and set the marker size to 100 mm. Print at 100% scale with "fit to page" off, check the black square with a ruler, keep a white border around it, and use matte paper to avoid glare. The exact size doesn't matter, since the tracker uses only each tag's center, but 10 cm reads reliably from 2.25 m.

**Goal patches.** Use a matte color that appears nowhere else in view and is far from the ball's orange. Blue is the default. Green also works. Avoid red: its hue wraps around, and one color range can't cover it.

**Measure each corner tag's center.**

![Top view of the field with the four corner tags, and an enlarged corner showing the distances a and b from the tag's center to the two nearest walls](images/corner-tags.svg)

1. Lightly draw the two diagonals of the black square. Its center is where they cross. Use the black square's corners, not the paper's.
2. Measure from that center to the inside faces of the two nearest walls, square to each wall.
3. Convert the two distances (in meters) to field coordinates:

   | Corner | x | y |
   | --- | --- | --- |
   | Far end, right | −1.0 + far-wall distance | −0.75 + right-wall distance |
   | Goal end, right | 1.0 − goal-wall distance | −0.75 + right-wall distance |
   | Goal end, left | 1.0 − goal-wall distance | 0.75 − left-wall distance |
   | Far end, left | −1.0 + far-wall distance | 0.75 − left-wall distance |

   For example, a goal-end, right-corner tag 9 cm from the goal wall and 7 cm from the right wall is at x = 1.0 − 0.09 = 0.91, y = −0.75 + 0.07 = −0.68.
4. Check: measure both diagonals between opposite tag centers with the tape. Each should match √((x₂ − x₁)² + (y₂ − y₁)²) from your coordinates to within about 1 cm. For the defaults `[-0.92, -0.67]` and `[0.92, 0.67]`, that is 2.28 m. If not, remeasure.

**Measure the robot tag.** The lab's plate sits off-center, so the tracker needs to know where it is relative to the robot. The robot's reference point is the middle of the wheel axle: halfway between the two wheels, on the line through their centers.

1. **Height:** from the floor to the plate's top surface.
2. **Offset:** from the axle's middle to the center of the plate's black square, as `[forward, left]` in meters. A plate to the right of center has a negative left value; one behind the axle has a negative forward value.
3. **Rotation:** the tracker treats the black square's top edge, as the pattern is defined, as pointing forward. Set `mounting_yaw` to the angle from that edge's direction to the robot's front, counterclockwise positive, in radians. On robot AR #4, the tag's top edge points to the robot's left, so `mounting_yaw` is −1.5708 (−90°). Rather than working it out, you can check it in [every session, step 4](#4-preview-without-motion): drive the robot forward and confirm the reported heading points the way it moves.

The example config `config/field.yaml` is set up for AR #4: ID 4, `mounting_yaw` −1.5708, and an offset of `[-0.02, -0.12]` (12 cm right of center, near the axle line) estimated from a photo. Measure the offset and height to confirm them, and change all three for a different robot. The plate sticks out about 8 cm past the right side of the robot. The navigator's collision checks use the robot's body outline, which doesn't include the plate. The plate is above the 10 cm walls, but it could hit a goal post or the defender.

### 5. Field config

Edit `config/field.local.yaml` (Git ignores it):

| Key | What to set |
| --- | --- |
| `field.corner_ids` | The four corner tag IDs, in order around the field's edge: far-end right, goal-end right, goal-end left, far-end left (tags 0 to 3 in the diagram). |
| `field.corner_xy` | Each corner tag's measured center, in the same order as `corner_ids`. |
| `tags.dictionary` | The ArUco set: `DICT_5X5_50`, matching the lab robots' plates. Loading the config fails if an ID isn't in the set (0 to 49). |
| `tags.robot_id`, `tags.defender_id` | The N from each robot's "AR #N" plate; leave `defender_id` as `null` without a defender. Loading fails if any two of the six IDs are the same. |
| `tags.robot_height` | The robot tag's measured height. |
| `tags.offset_xy` | The tag's offset from the axle center, `[forward, left]`, in meters. |
| `tags.mounting_yaw` | 0 if the tag's top edge faces forward; otherwise its rotation in radians. |
| `ball`, `goal` | OpenCV HSV color ranges: hue 0–179, saturation and brightness 0–255. Set them in [step 6](#6-ball-and-goal-colors). |

Leave the speed `limits` at their defaults (0.22 m/s and 2.84 rad/s, the Burger's maximum); learned plans are trained at those speeds.

### 6. Ball and goal colors

The tracker finds the ball and the two goal patches by color, so set their HSV ranges under the lab's lighting with `scripts/color_hsv.py`. Redo this if the lighting changes.

1. With the camera running, put the ball on the field and save a frame with the save button in `rqt_image_view`. Save a second frame with the ball in a darker spot, such as near a wall.
2. Read the ball's colors. Click several spots on the ball (the lit side, the shadowed side, near the edge), then press any key:

   ```bash
   /usr/bin/python3 scripts/color_hsv.py frame.png
   ```

   This uses the workstation's own Python, because the `.venv`'s OpenCV can't open windows. If it fails, do it without a window: `python scripts/color_hsv.py frame.png --grid` writes `frame_grid.png` with pixel coordinates drawn on it; read where the ball is, then run `python scripts/color_hsv.py frame.png --at X,Y X,Y X,Y` with a few spots on the ball.
3. Paste the suggested `lower` and `upper` under `ball:` in `config/field.local.yaml`.
4. Repeat steps 2 and 3 for the goal: click on both goal patches and paste the result under `goal:`.
5. Check the result with the tracker's own detection, using each saved frame:

   ```bash
   python scripts/color_hsv.py frame.png --check config/field.local.yaml
   ```

   It needs all four corner tags and the robot tag found, exactly one ball blob and exactly two goal blobs. It writes `frame_check.png` with what it found marked. If something else matches, such as skin, a wall or the robot, narrow the range on the channel that separates it: compare its values with `--at`. If part of the ball is missing, widen the range.

## Every session

### Quick start: `lab_session.sh`

`scripts/lab_session.sh` runs steps 1 to 4 below for you. From the repository root:

```bash
bash scripts/lab_session.sh ROBOT_NAME
```

It rebuilds anything that changed since your last pull, starts the robot base over SSH, checks the robot's topics, TF, clock and `ROS_DOMAIN_ID`, starts the camera and `rqt_image_view`, then starts bringup in preview mode. It stops with a clear message at the first thing that's wrong. Then it stays running and takes single keys:

| Key | Does |
| --- | --- |
| space | Emergency stop |
| `g` | Resume after an emergency stop |
| `m` | Restart bringup with motion on (step 5). Refuses if teleop or anything else publishes `/cmd_vel`. |
| `p` | Restart bringup in preview |
| `r` | Reset the field and goal calibration |
| `s` | Print `/rockbot/state` and the planner and navigator status once |
| `q` | Quit. Bringup stops first, so the navigator sends a zero command; then the camera and robot base. |

Options: `--drive` starts with motion on, `--no-viewer` skips the image viewer, `--skip-build` skips the rebuild, and `--keep-base` leaves the robot base running when you quit. Anything after `--` goes to the launch file, such as `-- planner_kind:=learned checkpoint:="$PWD/checkpoints/best.pt"`. Each process's log goes to `data/sessions/<timestamp>/`.

The script starts the base with `ssh ROBOT_NAME@ROBOT_NAME`; set `ROBOT_SSH=user@host` if that's different. It can only do this without a password, so run `ssh-copy-id ROBOT_NAME@ROBOT_NAME` once. Otherwise it asks you to start the base yourself (step 1) and waits for it.

You still do the preview checks in step 4 by hand. The emergency-stop key starts a ROS command, which takes a second or two, so stay within reach of the robot. The steps below are what the script does for when you want to run them one at a time.

### Step by step

Run `source scripts/lab_env.sh` from the repository root in **every** new workstation terminal.

### 1. Start the robot base

In its own terminal, and keep it open:

```bash
ssh ROBOT_NAME@ROBOT_NAME
ros2 launch turtlebot3_bringup robot.launch.py
```

### 2. Check the robot's topics

```bash
ros2 topic echo /scan --once              # note header.frame_id
ros2 run tf2_ros tf2_echo base_link base_scan    # use the frame_id from /scan
ros2 topic echo /odom --once
ros2 topic echo /imu --once
ros2 topic info /cmd_vel --verbose
```

Each should print without hanging. If the robot uses other topic names, pass `odom_topic:=`, `imu_topic:=`, `scan_topic:=` or `cmd_vel_topic:=` to the launch commands below. The robot and workstation clocks must be in sync; the navigator rejects stale or future timestamps.

### 3. Start the camera

```bash
ros2 run usb_cam usb_cam_node_exe --ros-args \
  --params-file "$PWD/config/overhead_camera.yaml" -r __ns:=/overhead
```

In another terminal:

```bash
ros2 topic hz /overhead/image_raw         # about the configured frame rate
ros2 run rqt_image_view rqt_image_view /overhead/image_raw
```

Confirm that it's the overhead view and that all four corner tags, both goal patches, the robot tag and the ball are visible.

### 4. Preview without motion

```bash
ros2 launch rockbot_ros bringup.launch.py \
  config:="$PWD/config/field.local.yaml" \
  robot_name:=ROBOT_NAME output_dir:="$PWD/data/episodes"
```

The tracker measures the field the first time it sees all four corner tags, and the goal the first time it sees both patches. It keeps those measurements, so afterwards people or the robot may block the markers. If you move the camera, a tag or the goal, reset so it measures again:

```bash
ros2 service call /rockbot/reset_calibration std_srvs/srv/Trigger '{}'
```

Check, using `ros2 topic echo`:

- [ ] `/rockbot/state` reports the robot and ball where they are. Place them on a few measured spots (the center, near each corner); positions should match within about 1 cm.
- [ ] Turning the robot in place changes the reported heading in the same direction (counterclockwise is positive).
- [ ] `/rockbot/trajectory` shows a sensible plan, and `/rockbot/candidate_cmd_vel` shows the commands the navigator would send.
- [ ] Covering the robot tag stops the candidate commands within 0.75 s. Covering the ball stops them within 0.4 s. Covering a corner tag changes nothing.

`/rockbot/planner_status` and `/rockbot/navigation_status` say why the planner or navigator is not producing commands. If the state tracker keeps logging that it's waiting for the robot, ball or goal, save a frame and run the check in [one-time setup, step 6](#6-ball-and-goal-colors).

In preview mode the navigator publishes nothing to `/cmd_vel`, so you can drive with keyboard teleop to record demonstrations ([data and training](data-and-training.md)). The navigator doesn't check teleop commands.

### 5. Drive

1. Stop teleop, Nav2 and anything else publishing `/cmd_vel`.
2. Stop the preview launch with Ctrl-C and restart it with motion enabled:

   ```bash
   ros2 launch rockbot_ros bringup.launch.py \
     config:="$PWD/config/field.local.yaml" enable_motion:=true \
     robot_name:=ROBOT_NAME output_dir:="$PWD/data/episodes"
   ```

3. Keep the emergency stop ready in a terminal:

   ```bash
   ros2 service call /rockbot/emergency_stop std_srvs/srv/SetBool '{data: true}'    # stop
   ros2 service call /rockbot/emergency_stop std_srvs/srv/SetBool '{data: false}'   # resume
   ```

Ctrl-C sends a zero command before exiting. If the process is killed or the network drops, it can't, so stay within reach of the robot.

To drive with a learned planner, see [data and training](data-and-training.md#try-a-checkpoint-on-the-robot).

## Known limits

- **LiDAR and the ball.** If the ball or bumper reaches the laser's height, the navigator treats it as an obstacle and may stop before contact. There is no exception for the ball yet. Check what `/scan` sees as the robot approaches the ball.
- **Assumptions.** The tracker assumes a flat field, a horizontal robot tag and correctly measured tag heights.
- **Frames.** Planning uses the `field` frame only. It isn't connected to ROS's `odom` or `map` frames or to Nav2.

Upstream references: [ROS Python environments](https://github.com/ros2/ros2_documentation/blob/humble/source/How-To-Guides/Using-Python-Packages.rst), [sensor message delivery settings](https://github.com/ros2/ros2_documentation/blob/humble/source/Concepts/Intermediate/About-Quality-of-Service-Settings.rst), [special values in LiDAR readings](https://www.ros.org/reps/rep-0117.html).
