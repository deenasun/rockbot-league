# Lab runbook

This runbook has two parts. **One-time setup** gets the workstation, the camera and the field ready. You only redo a step when the thing it covers changes. **Every session** is the checklist for each time you drive the robot.

Our ROS programs (**nodes**) run on the lab workstation, inside its Distrobox. You SSH into the TurtleBot only to start its motors and sensors.

## One-time setup

### Quick start: `lab_setup.sh`

`scripts/lab_setup.sh` walks you through the five steps below and asks before each one. Run it from the repository root, after `source /opt/ros/turtlebot3_ws/install/setup.bash`:

```bash
bash scripts/lab_setup.sh          # all five steps, in order
bash scripts/lab_setup.sh 3 4      # only the steps you name
```

| Step | What the script does |
| --- | --- |
| 1 Workstation | Sets up the `.venv`, builds the ROS nodes, offers to run the ROS tests, and installs the camera driver `usb_cam` if it's missing. |
| 2 Camera settings | Finds the C922 camera, shows the image sizes and frame rates it supports, and saves your choice in `config/overhead_camera.yaml`. |
| 3 Camera calibration | Opens the camera. You hold up a checkerboard and press Enter to save each view, then `d` when done. It then works out the calibration and saves it in `config/field.local.yaml`. |
| 4 Field markers | Asks for each corner tag's distances to its two nearest walls and works out the tag's position. Then asks for the robot tag's ID, height, offset and rotation, and saves everything in `config/field.local.yaml`. |
| 5 Ball and goal colors | Saves a frame from the camera. You click on the ball, then on the goal patches, and it saves their colors in `config/field.local.yaml`. Then it checks that the tracker finds them. |

Each question shows the current value in square brackets, such as `[9.0]`. Press Enter to keep it or type a new one. So if you move one corner tag, rerun `bash scripts/lab_setup.sh 4`, type that tag's two new distances, and press Enter through the rest.

You still put the markers on the field yourself. The sections below explain each step.

`config/field.local.yaml` is your own config for this field, and Git ignores it. It starts as a copy of `config/field.yaml`.

### 1. Workstation

From the repository root, in a bash terminal:

```bash
source /opt/ros/turtlebot3_ws/install/setup.bash
echo "$ROS_DISTRO"       # should be humble
echo "$ROS_DOMAIN_ID"    # must be the ID assigned to this workstation
bash scripts/bootstrap.sh lab
bash scripts/build_ros.sh
source scripts/lab_env.sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_ros_integration.py -q
```

The last command is an optional test. It checks that our ROS messages work after the build and that the robot doesn't move while motion is turned off.

When you pull new code, rebuild only what changed:

- Changes under `ros2_ws/` (the ROS nodes or `GameState.msg`): run `bash scripts/build_ros.sh`.
- Changes to `pyproject.toml` (new dependencies or commands): run `bash scripts/bootstrap.sh lab`.
- Changes only inside `src/rockbot_core/`: nothing to rerun. The `.venv` uses that folder directly.

**Always build with `scripts/build_ros.sh`, not `colcon build`.** Our ROS nodes import code from `rockbot_core`, which is installed only in the project's `.venv`. A plain `colcon build` sets the nodes up to run with the workstation's own Python, which doesn't look in the `.venv`, so every node fails with `ModuleNotFoundError: No module named 'rockbot_core'`. The script runs colcon with the `.venv`'s Python instead.

**Running pytest on the workstation:** start the command with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. The `.venv` can see ROS's own Python packages, and without it pytest tries to load ROS's pytest plugins, which fail with our newer pytest. Our tests don't need them.

If `ros2 pkg executables usb_cam` doesn't list `usb_cam_node_exe`, install the camera driver inside the Distrobox. Do this again whenever the lab rebuilds the Distrobox:

```bash
sudo apt update && sudo apt install ros-humble-usb-cam v4l-utils
```

### 2. Camera settings

Plug the C922 into the workstation, then list its device path and the formats it supports:

```bash
v4l2-ctl --list-devices                        # use the first path listed for the C922
v4l2-ctl -d /dev/video0 --list-formats-ext
```

Put these values in `config/overhead_camera.yaml`:

| Setting | Value |
| --- | --- |
| `video_device` | The first device path, such as `/dev/video0`. The second path carries metadata, not images. |
| `pixel_format` | `mjpeg2rgb` if `MJPG` is listed (it is on the C922), otherwise `yuyv2rgb`. |
| `image_width`, `image_height` | One of the listed sizes. A bigger image makes the tags sharper but takes longer to process. We use 1920x1080. |
| `framerate` | One of the rates listed for that size. 20 is enough. |

If you change the image size, redo the calibration in step 3. The calibration only fits the size it was made at.

### 3. Camera calibration

The camera's lens bends the image a little, most of all near the edges. The calibration measures that bending so the tracker can straighten each frame before it looks for tags. Redo it after changing the image size, focus or lens.

1. Start the camera (see [every session, step 3](#3-start-the-camera)).
2. In another terminal, start the node that saves frames:

   ```bash
   ros2 run rockbot_ros calibration_capture --ros-args \
     -p image_topic:=/overhead/image_raw -p output_dir:="$PWD/data/calibration"
   ```

3. Hold a printed checkerboard in view. When the image in `rqt_image_view` is sharp, save the frame:

   ```bash
   ros2 service call /calibration_capture/save std_srvs/srv/Trigger '{}'
   ```

   Save about 15 views. Move the board all over the image, including each edge and each corner, and change its distance and tilt. The corners matter most: the field tags are there, and a calibration made only from views near the middle can bend the corners badly. Fill a good part of the image with the board, too, since small, far-away boards are often not detected.
4. Stop the node with Ctrl-C and compute the calibration from the folder it printed:

   ```bash
   rockbot calibrate data/calibration/YOUR_CAPTURE_DIRECTORY \
     --cols 7 --rows 6 --square 0.025 \
     --config config/field.local.yaml --output config/field.local.yaml
   ```

   `--cols` and `--rows` count the board's **inner** corners, where four squares meet. `--square` is one square's side in meters. If `config/field.local.yaml` doesn't exist yet, leave out `--config`, and the command starts from `config/field.yaml`.

The command prints how many images it used and how many it couldn't find the board in, plus the RMS reprojection error: how far, in pixels, the calibration's predicted board corners are from the ones it found. Under about 1 pixel is good. A low number only shows that the calibration fits the views you took, so look at a frame of the field with the check in [step 5](#5-ball-and-goal-colors). If the image looks bent or tags near the corners go missing, retake the views with more of them near the corners.

### 4. Field markers

The field is 2.0 m by 1.5 m, measured between the inside faces of the walls. The planners and the learned model assume this size. If the camera can't see the whole field, move the camera rather than shrinking the field.

**Coordinates.** The field's center is (0, 0). Facing the goal, +x points toward the goal and +y points left. The walls are at x = −1.0 and +1.0, and y = −0.75 and +0.75. The goal opening is at x = 1.0, between y = −0.2 and +0.2.

The tracker needs these markers, all in view of the camera:

| Marker | Where it goes |
| --- | --- |
| 4 corner tags | Flat on the floor, one near each corner, inside the walls. You print these. |
| Robot tag | Already on each lab Burger: the plate labeled "AR #N" next to the LiDAR. Its ID is N. |
| Defender tag (only with a defender) | The other robot's own "AR #N" plate. |
| Goal patches | Two pieces of solid, matte color on the floor, one under each goal post. |

The lab robots' plates are ArUco tags from the **5x5** set (OpenCV's `DICT_5X5_50`, IDs 0 to 49). The tracker reads only one set, so print the corner tags from the same set. The example config uses IDs 0 to 3. A robot whose plate has the same ID as a corner tag would be mistaken for that corner, so keep such robots out of view or choose other corner IDs.

**Printing corner tags.** Use any ArUco generator, such as chev.me/arucogen. Choose the 5x5 dictionary (50 markers), enter the ID, and set the size to 100 mm. Print at 100% scale with "fit to page" off, and keep the white border around the black square. Matte paper avoids glare. The exact size doesn't matter, because the tracker only uses each tag's center, but 10 cm tags read reliably from 2 to 3 m away.

**Goal patches.** Pick a matte color that appears nowhere else in view and looks nothing like the ball. Avoid red: its hue sits at both ends of the color scale, which makes it awkward to match.

**Measure each corner tag's center.**

![Top view of the field with the four corner tags, and an enlarged corner showing the distances a and b from the tag's center to the two nearest walls](images/corner-tags.svg)

1. Find the center of the black square: lightly draw its two diagonals and see where they cross. Use the corners of the black square, not of the paper.
2. Measure from that center to the inside faces of the two nearest walls, straight across to each wall.
3. Enter the two distances in `lab_setup.sh` step 4, which works out the coordinates. To do it by hand, convert the distances to meters and use this table:

   | Corner | x | y |
   | --- | --- | --- |
   | Far end, right | −1.0 + far-wall distance | −0.75 + right-wall distance |
   | Goal end, right | 1.0 − goal-wall distance | −0.75 + right-wall distance |
   | Goal end, left | 1.0 − goal-wall distance | 0.75 − left-wall distance |
   | Far end, left | −1.0 + far-wall distance | 0.75 − left-wall distance |

   For example, a tag in the goal-end right corner, 9 cm from the goal wall and 7 cm from the right wall, is at x = 1.0 − 0.09 = 0.91 and y = −0.75 + 0.07 = −0.68.
4. Check: measure both diagonals between opposite tag centers with a tape measure. The script prints what they should be. They should match within about 1 cm; if not, measure again.

**Measure the robot tag.** The plate isn't centered on the robot, so the tracker needs to know where it sits. The robot's position is the middle of its wheel axle: halfway between the two wheels.

1. **Height:** from the floor to the top of the plate.
2. **Offset:** from the middle of the axle to the center of the plate's black square, as `[forward, left]`. A plate to the right of center has a negative left value. One behind the axle has a negative forward value.
3. **Rotation:** the tracker treats the top edge of the tag's pattern as the robot's front. If the tag is mounted turned, `mounting_yaw` says by how much: the angle from the top edge's direction to the robot's front, counterclockwise positive. On AR #4, the top edge points to the robot's left, so `mounting_yaw` is −90° (−1.5708 rad). You can also find it by trial in [every session, step 4](#4-preview-without-motion): drive the robot forward and check that the reported heading points the way it moves.

The plate sticks out past the right side of the robot. The navigator's collision checks use the robot's body outline, which doesn't include the plate. The plate is higher than the 10 cm walls, but it could still hit a goal post or the defender.

If you'd rather edit `config/field.local.yaml` by hand, these are the keys the script sets:

| Key | What it holds |
| --- | --- |
| `field.corner_ids` | The four corner tag IDs, in order around the field: far-end right, goal-end right, goal-end left, far-end left (tags 0 to 3 in the diagram). |
| `field.corner_xy` | Each corner tag's center in meters, in the same order. |
| `tags.dictionary` | `DICT_5X5_50`, to match the lab robots' plates. The config won't load if an ID isn't in the set (0 to 49). |
| `tags.robot_id`, `tags.defender_id` | The N from each robot's "AR #N" plate. Leave `defender_id` as `null` without a defender. The config won't load if two tags share an ID. |
| `tags.robot_height` | The robot tag's height, in meters. |
| `tags.offset_xy` | The tag's offset from the middle of the axle, `[forward, left]`, in meters. |
| `tags.mounting_yaw` | The tag's rotation in radians; 0 if its top edge faces forward. |

Leave the speed `limits` at their defaults (0.22 m/s and 2.84 rad/s, the Burger's top speeds). The learned planners were trained at those speeds.

### 5. Ball and goal colors

The tracker finds the ball and the two goal patches by their color, so it needs to know what those colors look like under the lab's lighting. Redo this step if the lighting, the ball or the goal patches change. `lab_setup.sh` step 5 does all of it; this is what happens.

Colors are stored as HSV ranges: a `lower` and an `upper` value for hue (the color itself, 0 to 179 in OpenCV), saturation (how strong the color is, 0 to 255) and value (how bright it is, 0 to 255). A pixel belongs to the ball if all three of its values fall inside the ball's range.

1. Put the ball on the field and save a frame of the camera image, for example with the save button in `rqt_image_view`.
2. Click the ball's colors:

   ```bash
   /usr/bin/python3 scripts/color_hsv.py frame.png --save ball
   ```

   A window shows the frame. Click 5 or more spots on the ball: its bright side, its shadowed side and near its edge. Then press any key. The script prints each spot's HSV values, suggests a range that covers them with some margin, and saves it under `ball:` in `config/field.local.yaml`. Leave out `--save ball` to only print the range.

   On the workstation, run it with `/usr/bin/python3`, the workstation's own Python, because the `.venv`'s OpenCV can't open windows there. On a Mac, the `.venv`'s `python` works. You can also do this on your laptop with a frame copied from the lab. If no window opens, `python scripts/color_hsv.py frame.png --grid` saves `frame_grid.png` with pixel coordinates drawn on it. Find the ball's coordinates there, then run `python scripts/color_hsv.py frame.png --at X,Y X,Y X,Y --save ball`.
3. Do the same for the goal with `--save goal`, clicking 3 or more spots on each goal patch.
4. Check what the tracker finds, using the `.venv`'s Python:

   ```bash
   python scripts/color_hsv.py frame.png --check config/field.local.yaml
   ```

   It straightens the frame with the calibration, just like the tracker, then reports which tags it finds and how many ball and goal shapes match. It also saves `frame_check.png` with everything it found marked. The tracker needs all four corner tags, the robot tag, exactly one ball and exactly two goal patches.

   If something else also matches, such as skin, a wall or the robot, narrow the range until it doesn't: compare its values with the ball's using `--at`. If the ball isn't found, or only part of it is, click more spots on it, especially on the darker parts. If tags are missing in the check, look at `frame_check.png`. A bent image means the calibration needs redoing ([step 3](#3-camera-calibration)).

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

In preview mode the whole system runs, but the navigator never sends commands to the robot. It publishes what it *would* send on `/rockbot/candidate_cmd_vel` instead. This step checks that the system sees the field correctly before anything moves on its own.

#### Start the preview

```bash
ros2 launch rockbot_ros bringup.launch.py \
  config:="$PWD/config/field.local.yaml" \
  robot_name:=ROBOT_NAME output_dir:="$PWD/data/episodes"
```

The tracker measures the field the first time it sees all four corner tags, and the goal the first time it sees both goal patches. Keep those markers uncovered until then. After that it remembers them, so it doesn't matter if people or the robot block them. If you move the camera, a tag or the goal, reset so it measures again:

```bash
ros2 service call /rockbot/reset_calibration std_srvs/srv/Trigger '{}'
```

#### Open terminals to watch

Open a terminal for each of these and leave them running. Each one needs `source scripts/lab_env.sh` first.

```bash
ros2 topic echo /rockbot/state --field robot      # robot x, y (meters) and theta (radians)
ros2 topic echo /rockbot/state --field ball       # ball x, y (meters)
ros2 topic echo /rockbot/navigation_status        # why the navigator isn't sending commands
ros2 topic echo /rockbot/planner_status           # why the planner isn't planning
```

If `--field` doesn't work on your ROS version, run `ros2 topic echo /rockbot/state` and read the `robot:` and `ball:` sections. Start by running `ros2 topic echo /rockbot/state --once` and checking that `valid` is `true`. If it isn't, the `reason` field says what's missing.

#### Check positions

The field's center is (0, 0). Facing the goal, +x points toward the goal and +y points left. The walls are at x = ±1.0 and y = ±0.75.

1. Put a small piece of tape at the center and at one spot near each corner, such as (0.6, 0.4), (0.6, −0.4), (−0.6, 0.4) and (−0.6, −0.4). For example, (0.6, 0.4) is 40 cm from the goal wall and 35 cm from the left wall.
2. Pick up the robot and set it down so the middle of its wheel axle, halfway between the two wheels, is over a piece of tape. The reported position is for that point, not for the tag, which sits about 12 cm to the right.
3. Read `x` and `y` in the robot terminal. They should be within about 0.01 (1 cm) of the spot. Repeat for each spot.
4. Do the same with the ball, setting its center on each piece of tape. Keep the robot out of the way so it doesn't hide the ball from the camera.

If the positions are off by much more than 1 cm, recheck the corner tag measurements ([one-time setup, step 4](#4-field-markers)) and the camera calibration ([step 3](#3-camera-calibration)).

#### Check the heading

The wheel motors resist being turned by hand while the robot base is running, so drive the robot with keyboard teleop. This is safe in preview mode because teleop is the only thing sending commands. In a new terminal:

```bash
export TURTLEBOT3_MODEL=burger
ros2 run turtlebot3_teleop teleop_keyboard
```

Each key press changes the speed a little: `a` and `d` turn left and right, `w` and `x` speed up and slow down, and `s` stops. Tap a key a few times, then press `s`.

1. Turn the robot left (counterclockwise). `theta` in the robot terminal should go up. A quarter turn is about 1.57.
2. Turn it right (clockwise). `theta` should go down.
3. Point the robot at the goal and drive it forward a little. `theta` should be near 0, `x` should go up, and `y` should stay about the same.

If `theta` is off by a fixed amount, such as about 1.57 or 3.14 when the robot faces the goal, `tags.mounting_yaw` in `field.local.yaml` is wrong by that much. Fix it and restart the preview.

#### Check the plan and commands

```bash
ros2 topic echo /rockbot/trajectory --once
ros2 topic echo /rockbot/candidate_cmd_vel
```

The trajectory's `start` should match where the robot is, and its 8 `waypoints` should lead toward the ball and then toward the goal. `candidate_cmd_vel` should keep printing commands that make sense: for example, if the ball is to the robot's left, `angular.z` should be positive. The robot won't move from these commands.

#### Check that covering markers stops the commands

This checks that the navigator stops when it loses sight of the robot or ball. Keep `candidate_cmd_vel` printing, and in another terminal watch how often it arrives:

```bash
ros2 topic hz /rockbot/candidate_cmd_vel
```

1. Cover the robot's tag with your hand or a piece of paper. Commands should stop within 0.75 s, and `navigation_status` should say why. Uncover it, and they should start again.
2. Pick up or cover the ball. Commands should stop within 0.4 s, which looks almost instant. Put it back.
3. Cover one corner tag. Nothing should change, because the tracker already measured the field.

You can't time 0.4 s by eye. To check the exact numbers, record with `ros2 bag record /rockbot/candidate_cmd_vel /rockbot/state` while you cover each marker. Then compare the time of the last command with `robot_observed_stamp` or `ball_observed_stamp` in the state.

#### If something is wrong

`/rockbot/planner_status` and `/rockbot/navigation_status` say why the planner or navigator isn't producing commands. If the state tracker keeps logging that it's waiting for the robot, ball or goal, save a frame and run the check in [one-time setup, step 5](#5-ball-and-goal-colors).

You can also use teleop in preview mode to record demonstrations ([data and training](data-and-training.md)). The navigator doesn't check teleop commands, so watch the robot. Stop teleop before step 5: `lab_session.sh` won't turn motion on while anything else publishes `/cmd_vel`.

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
