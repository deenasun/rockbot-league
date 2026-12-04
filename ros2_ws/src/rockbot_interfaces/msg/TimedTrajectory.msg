# header.stamp is the observation time that conditioned this trajectory.
std_msgs/Header header
geometry_msgs/Pose2D start
# Future poses at dt, 2*dt, ... 8*dt relative to header.stamp.
geometry_msgs/Pose2D[8] waypoints
float64 dt
string planner
