# rockbot_ros

The ROS 2 side of Rockbot League: `sim_node`, `field_tracker`, `state_estimator`, `planner_node`,
`feasibility_node`, `tracker_node` and `referee_node`. The logic is in the `rockbot` package at the repo root, and
the same code runs in the headless sim loop and here.

## Build on the lab machine (ROS 2 Humble, Python 3.10)

```bash
distrobox enter ros2
cd ~/ros_workspaces/rockbot-league/ros2_ws
colcon build
source install/setup.bash
export PYTHONPATH=$HOME/ros_workspaces/rockbot-league:$PYTHONPATH
```

colcon does not install `rockbot`, a plain Python package. The `PYTHONPATH` line puts the repo root on the path,
and like `source install/setup.bash` it goes in every new terminal. The sim also needs
`pip install --user mujoco pillow pyyaml`, and the flow and mse planners need `pip install --user torch`. numpy and
OpenCV come with ROS; the field tracker works with the lab's OpenCV 4.5 `cv2.aruco` as well as 4.7 and later. Over
ssh, with no display for MuJoCo's renderer, `export MUJOCO_GL=egl` before launching the sim.

## Run

```bash
ros2 launch rockbot_ros sim.launch.py scene:=wrong_side seed:=3 planner:=scripted
ros2 launch rockbot_ros sim.launch.py use_vision:=true planner:=flow checkpoint:=$HOME/ros_workspaces/rockbot-league/runs/flow-v1
ros2 param set /sim_node seed 4 && ros2 service call /referee/reset std_srvs/srv/Trigger
```

`use_vision:=true` adds `field_tracker` and `state_estimator` on the sim's overhead image; without it the sim
publishes `/state/robot` and `/state/ball` itself. `/referee/reset` logs the trial and resets the sim to its `scene`
and `seed` parameters.

On the field, with the TurtleBot brought up as in Lab 4 and the overhead C922 plugged into the workstation:

```bash
source ~/ros_workspaces/lab4/install/setup.bash   # usb_cam, if apt's ros-humble-usb-cam is not installed
ros2 launch rockbot_ros robot.launch.py planner:=scripted video_device:=/dev/video0
```

Add `robot:=apple` only if `ros2 topic list` shows that robot's `odom`, `imu`, `scan` and `cmd_vel` under `/apple/`.
`config/overhead_camera.yaml` is Lab 4's C922 calibration; recalibrate the overhead camera with Lab 6's tools for
the best tag poses. The ball's HSV band is the `field_tracker` parameters `ball_lower` and `ball_upper`
(OpenCV hue runs 0 to 179), e.g. `ros2 run rockbot_ros field_tracker --ros-args -p ball_lower:="[5, 100, 80]"`.

## Topics

| Topic | Type | From |
|---|---|---|
| `/overhead/image_raw`, `/overhead/camera_info` | Image, CameraInfo | usb_cam or sim_node |
| `/odom`, `/imu`, `/scan`, `/camera/image_raw` | Odometry, Imu, LaserScan, Image | TurtleBot or sim_node |
| `/field/robot_pose`, `/field/defender_pose`, `/field/ball` | PoseStamped, PoseStamped, PointStamped | field_tracker or sim_node |
| `/state/robot`, `/state/ball` | Odometry (field frame, pose and twist) | state_estimator or sim_node |
| `/plan` (8 poses, stamped +0.25 k s), `/plan_checked` | Path | planner_node, feasibility_node |
| `/replan` | Empty | feasibility_node, when it cuts a chunk |
| `/cmd_vel` | Twist | tracker_node |
| `/referee/goal`, `/referee/status`, `/referee/trial` | Bool, String, Int32 | referee_node |

Services: `/sim/reset`, `/referee/reset` and `/field_tracker/recalibrate`, all `std_srvs/Trigger`.

## Tests without ROS

`tests/fake_ros` stands in for rclpy, the message packages and cv_bridge, with an executor on a simulated clock.
The nodes then run on a laptop: `uv run pytest tests/test_ros*.py tests/test_sensing*.py`.
