import math

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan
from std_srvs.srv import Trigger

from rockbot.field import CONTROL_DT, WHEEL_RADIUS, WHEEL_SEPARATION
from rockbot.sensing.field_tracker import camera_matrix_from_fov
from rockbot.sim.world import LIDAR_RANGE, World
from rockbot_ros.conversions import ball_odometry, robot_odometry, seconds_to_stamp, set_pose

COMMAND_TIMEOUT = 0.5


def camera_info(stamp, frame, width, height, fovy):
    matrix = camera_matrix_from_fov(width, height, fovy)
    msg = CameraInfo()
    msg.header.stamp = stamp
    msg.header.frame_id = frame
    msg.width = width
    msg.height = height
    msg.distortion_model = "plumb_bob"
    msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]
    msg.k = [float(value) for value in matrix.flatten()]
    msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    msg.p = [float(value) for value in np.hstack([matrix, np.zeros((3, 1))]).flatten()]
    return msg


class SimNode(Node):
    def __init__(self):
        super().__init__("sim_node")

        self.declare_parameter("scene", "kickoff")
        self.declare_parameter("seed", 0)
        self.declare_parameter("use_vision", False)    # true: field_tracker and state_estimator make /field and /state
        self.declare_parameter("noise", True)          # tracker noise on /field and /state, as world.observe() adds
        self.declare_parameter("speed", 1.0)           # real-time factor
        self.declare_parameter("scan_rate", 5.0)
        self.declare_parameter("overhead_rate", 10.0)
        self.declare_parameter("overhead_width", 960)
        self.declare_parameter("overhead_height", 720)
        self.declare_parameter("onboard_rate", 5.0)
        self.declare_parameter("onboard_width", 320)
        self.declare_parameter("onboard_height", 240)

        self.use_vision = self.get_parameter("use_vision").value
        self.noise = self.get_parameter("noise").value
        self.overhead_size = (self.get_parameter("overhead_width").value, self.get_parameter("overhead_height").value)
        self.onboard_size = (self.get_parameter("onboard_width").value, self.get_parameter("onboard_height").value)
        self.scan_every = self.ticks_between(self.get_parameter("scan_rate").value)
        self.overhead_every = self.ticks_between(self.get_parameter("overhead_rate").value)
        self.onboard_every = self.ticks_between(self.get_parameter("onboard_rate").value)

        cameras = []
        if self.overhead_every:
            cameras.append("overhead")
        if self.onboard_every:
            cameras.append("onboard")
        self.world = World(scene=self.get_parameter("scene").value, seed=self.get_parameter("seed").value,
                           cameras=tuple(cameras))
        self.bridge = CvBridge()

        self.clock_pub = self.create_publisher(Clock, "/clock", 10)
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.imu_pub = self.create_publisher(Imu, "/imu", 10)
        self.scan_pub = self.create_publisher(LaserScan, "/scan", 10)
        self.onboard_pub = self.create_publisher(Image, "/camera/image_raw", 1)
        self.onboard_info_pub = self.create_publisher(CameraInfo, "/camera/camera_info", 1)
        self.overhead_pub = self.create_publisher(Image, "/overhead/image_raw", 1)
        self.overhead_info_pub = self.create_publisher(CameraInfo, "/overhead/camera_info", 1)
        if not self.use_vision:
            self.robot_pose_pub = self.create_publisher(PoseStamped, "/field/robot_pose", 10)
            self.defender_pose_pub = self.create_publisher(PoseStamped, "/field/defender_pose", 10)
            self.ball_pub = self.create_publisher(PointStamped, "/field/ball", 10)
            self.robot_state_pub = self.create_publisher(Odometry, "/state/robot", 10)
            self.ball_state_pub = self.create_publisher(Odometry, "/state/ball", 10)

        self.create_subscription(Twist, "/cmd_vel", self.cmd_vel_callback, 10)
        self.create_service(Trigger, "/sim/reset", self.reset_callback)

        self.clock_offset = 0.0
        self.start_episode()
        self.timer = self.create_timer(CONTROL_DT / self.get_parameter("speed").value, self.tick)

        self.get_logger().info(
            f"sim: {self.world.scene_name} seed {self.world.seed}, "
            f"{'vision' if self.use_vision else 'ground truth'} state, cameras {cameras}"
        )

    def ticks_between(self, rate):
        if rate <= 0:
            return 0
        return max(1, int(round(1.0 / (rate * CONTROL_DT))))

    def start_episode(self):
        self.ticks = 0
        self.fresh = True
        self.command = (0.0, 0.0)
        self.command_time = None
        self.last_wheels = self.world.wheel_positions()

    def cmd_vel_callback(self, msg):
        self.command = (msg.linear.x, msg.angular.z)
        self.command_time = self.get_clock().now()

    def command_age(self):
        if self.command_time is None:
            return math.inf
        return (self.get_clock().now() - self.command_time).nanoseconds * 1e-9

    def reset_callback(self, request, response):
        scene = self.get_parameter("scene").value
        seed = self.get_parameter("seed").value
        self.clock_offset += self.world.time + CONTROL_DT
        self.world.reset(scene=scene, seed=seed)
        self.start_episode()
        self.get_logger().info(f"reset to {scene} seed {seed}")
        response.success = True
        response.message = f"{scene} seed {seed}"
        return response

    def tick(self):
        # the first tick of an episode publishes the start, every later one steps the world first
        if self.fresh:
            self.fresh = False
        else:
            linear, angular = self.command
            if self.command_age() > COMMAND_TIMEOUT:
                linear, angular = 0.0, 0.0
            self.world.step(linear, angular)

        stamp = seconds_to_stamp(self.clock_offset + self.world.time)
        clock = Clock()
        clock.clock = stamp
        self.clock_pub.publish(clock)

        sensors = self.world.sensors()
        self.publish_odometry(stamp, sensors)
        self.publish_imu(stamp, sensors["imu"])
        if self.scan_every and self.ticks % self.scan_every == 0:
            self.publish_scan(stamp, sensors["scan"])
        if not self.use_vision:
            self.publish_field(stamp)
        if self.overhead_every and self.ticks % self.overhead_every == 0:
            self.publish_camera(stamp, "overhead", self.overhead_size, self.overhead_pub, self.overhead_info_pub)
        if self.onboard_every and self.ticks % self.onboard_every == 0:
            self.publish_camera(stamp, "onboard", self.onboard_size, self.onboard_pub, self.onboard_info_pub)
        self.ticks += 1

    def publish_odometry(self, stamp, sensors):
        wheels = sensors["wheel_positions"]
        left, right = (wheels - self.last_wheels) * WHEEL_RADIUS / CONTROL_DT
        self.last_wheels = wheels
        x, y, theta = sensors["odom"]
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_footprint"
        set_pose(msg.pose.pose, x, y, theta)
        msg.twist.twist.linear.x = float((left + right) / 2)
        msg.twist.twist.angular.z = float((right - left) / WHEEL_SEPARATION)
        self.odom_pub.publish(msg)

    def publish_imu(self, stamp, imu):
        msg = Imu()
        msg.header.stamp = stamp
        msg.header.frame_id = "imu_link"
        msg.orientation_covariance[0] = -1.0
        msg.angular_velocity.z = float(imu[0])
        msg.linear_acceleration.x = float(imu[1])
        msg.linear_acceleration.y = float(imu[2])
        self.imu_pub.publish(msg)

    def publish_scan(self, stamp, ranges):
        msg = LaserScan()
        msg.header.stamp = stamp
        msg.header.frame_id = "base_scan"
        msg.angle_min = 0.0
        msg.angle_increment = 2 * math.pi / len(ranges)
        msg.angle_max = msg.angle_increment * (len(ranges) - 1)
        msg.scan_time = CONTROL_DT * self.scan_every
        msg.range_min = float(LIDAR_RANGE[0])
        msg.range_max = float(LIDAR_RANGE[1])
        msg.ranges = np.asarray(ranges, dtype=np.float64).tolist()
        self.scan_pub.publish(msg)

    def publish_field(self, stamp):
        state = self.world.observe() if self.noise else self.world.state()
        robot = PoseStamped()
        robot.header.stamp = stamp
        robot.header.frame_id = "field"
        set_pose(robot.pose, *state.robot)
        self.robot_pose_pub.publish(robot)
        if state.defender is not None:
            defender = PoseStamped()
            defender.header.stamp = stamp
            defender.header.frame_id = "field"
            set_pose(defender.pose, *state.defender)
            self.defender_pose_pub.publish(defender)
        ball = PointStamped()
        ball.header.stamp = stamp
        ball.header.frame_id = "field"
        ball.point.x = float(state.ball[0])
        ball.point.y = float(state.ball[1])
        self.ball_pub.publish(ball)
        # the ball goes out first: a new robot state is what triggers the planner
        self.ball_state_pub.publish(ball_odometry(stamp, state.ball, state.ball_velocity))
        self.robot_state_pub.publish(robot_odometry(stamp, state.robot, state.robot_velocity))

    def publish_camera(self, stamp, camera, size, image_pub, info_pub):
        width, height = size
        frame = self.world.render(camera, width, height, overlay=False)
        image = self.bridge.cv2_to_imgmsg(frame, encoding="rgb8")
        image.header.stamp = stamp
        image.header.frame_id = camera
        image_pub.publish(image)
        fovy = float(self.world.model.cam_fovy[self.world.model.camera(camera).id])
        info_pub.publish(camera_info(stamp, camera, width, height, fovy))


def main(args=None):
    rclpy.init(args=args)
    node = SimNode()
    rclpy.spin(node)
    node.world.close()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
