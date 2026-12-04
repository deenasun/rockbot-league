# header.stamp is the time of the observation this trajectory was planned from.
std_msgs/Header header
geometry_msgs/Pose2D start
# Where the robot should be at dt, 2*dt, ... 8*dt seconds after header.stamp.
geometry_msgs/Pose2D[8] waypoints
float64 dt
string planner
