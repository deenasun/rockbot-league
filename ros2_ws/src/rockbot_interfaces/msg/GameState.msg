# header.stamp is CAMERA OBSERVATION time, not publication time.
# header.frame_id is the calibrated field frame. SI units throughout.
std_msgs/Header header
geometry_msgs/Pose2D robot
geometry_msgs/Point ball
geometry_msgs/Vector3 ball_velocity
# Ground-plane endpoints, ordered low y to high y. Score toward +x.
geometry_msgs/Point[2] goal_posts
bool valid
string reason
