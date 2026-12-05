# Planning data on the robot and in simulation

The robot uses one Python planning contract: **`plan(State) -> Trajectory`**. Both `GeometricPlanner` and the robot `FlowPlanner` follow it. `State` contains the current field estimate; `Trajectory` contains eight future robot poses, 0.25 seconds apart. The trajectory keeps the state observation time so the navigator can account for planning and message delays.

On the robot, the data moves through these steps:

1. The state tracker combines camera, odometry, and IMU readings into `State` and publishes a ROS `GameState` message.
2. The planner node converts that message back to `State`, calls the selected planner, and publishes its `Trajectory` as a ROS `TimedTrajectory` message.
3. The navigator node converts the messages to `State` and `Trajectory`, checks the plan and LiDAR scan, and publishes a velocity `Twist` or a stop command.

The ROS conversions live in `ros2_ws/src/rockbot_ros/rockbot_ros/conversions.py`. They translate messages at node boundaries; they do not change the planning contract. The robot flow planner lives in `src/rockbot_core/learning/flow.py`. It turns `State` into the model's 12 features, decodes sampled waypoints, checks the trajectory, and uses the geometric planner if the sample is rejected.

Simulation, data preparation, and evaluation use `FieldState`, whose positions are NumPy arrays. Their offline `FlowSampler` returns an array of eight `(x, y, heading)` waypoints. It lives in `src/rockbot_core/planners/flow.py`. The simulation `Pilot` converts `FieldState` to `State` at the controller boundary, then uses the same trajectory validation and navigator as the robot.

Both paths use the same checkpoint, feature order, model action format, and ball-to-goal coordinate transform. The offline sampler's array output is for simulation and evaluation; the robot navigator receives a checked `Trajectory`.
