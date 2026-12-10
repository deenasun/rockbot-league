# header.stamp is the time this estimate is for. The *_observed_stamp fields keep the time of the
# last real observation and do not move forward while the state is being predicted.
# header.frame_id is the calibrated field frame. All values are in SI units.
std_msgs/Header header
geometry_msgs/Pose2D robot
geometry_msgs/Point ball
geometry_msgs/Vector3 ball_velocity
# The two goal posts on the floor, lower y first. The robot scores toward +x.
geometry_msgs/Point[2] goal_posts
bool valid
string reason

# The robot's latest velocity in its own frame: x is forward speed in m/s, z is turning rate in rad/s.
geometry_msgs/Vector3 robot_velocity
bool defender_present
geometry_msgs/Point defender
builtin_interfaces/Time robot_observed_stamp
builtin_interfaces/Time ball_observed_stamp
# The robot pose the camera last actually saw. Training labels use it instead of the predicted pose.
geometry_msgs/Pose2D robot_observed_pose

# The robot's own front camera, when it runs. front_stamp is the time of its latest frame. front_ball_seen says whether its latest
# frames show the ball, and front_ball is then the ball's center relative to the robot: x forward and y left of the axle middle, in meters.
bool front_camera
builtin_interfaces/Time front_stamp
bool front_ball_seen
geometry_msgs/Point front_ball
