# header.stamp is estimate time; source observation stamps never advance during prediction.
# header.frame_id is the calibrated field frame. SI units throughout.
std_msgs/Header header
geometry_msgs/Pose2D robot
geometry_msgs/Point ball
geometry_msgs/Vector3 ball_velocity
# Ground-plane endpoints, ordered low y to high y. Score toward +x.
geometry_msgs/Point[2] goal_posts
bool valid
string reason

# Latest body-frame velocity; x is linear m/s, z is angular rad/s.
geometry_msgs/Vector3 robot_velocity
bool defender_present
geometry_msgs/Point defender
builtin_interfaces/Time robot_observed_stamp
builtin_interfaces/Time ball_observed_stamp
# Actual last visual robot pose, used for training labels instead of predicted motion.
geometry_msgs/Pose2D robot_observed_pose
