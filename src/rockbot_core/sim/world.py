"""The simulated field in MuJoCo: our TurtleBot3 Burger, the foam ball, and an optional defender that does not move.

World runs the physics every PHYSICS_DT. Every CONTROL_DT it takes a forward speed and turning rate, like a /cmd_vel message, and returns the true FieldState. The same object also gives access to the robot's sensors, the named cameras and an overlay that draws planned waypoints.
"""

import mujoco
import numpy as np

from rockbot_core.field import (
    BALL_RADIUS,
    CONTROL_DT,
    PHYSICS_DT,
    WHEEL_RADIUS,
    WHEEL_SEPARATION,
    FieldState,
    goal_scored,
    wrap_angle,
)
from rockbot_core.sim.model import MODEL_PATH, WHEEL_SPEED_LIMIT
from rockbot_core.sim.scenes import sample_scene

CAMERAS = ("overhead", "onboard", "chase", "broadcast", "goal")
STEPS_PER_CONTROL = round(CONTROL_DT / PHYSICS_DT)
SETTLE_STEPS = 50
PARKED = np.array([0.0, 0.0, -2.0])

TRACKER_POSITION_NOISE = 0.01
TRACKER_ANGLE_NOISE = 0.02
LIDAR_RAYS = 360
LIDAR_RANGE = (0.12, 3.5)
LIDAR_NOISE = 0.01
ENCODER_TICK = 2 * np.pi / 4096
GYRO_NOISE = 0.003
ACCEL_NOISE = 0.02

CHASE_DISTANCE = 1.05
CHASE_ELEVATION = -35.0
CHASE_LEAD = 0.35
CHASE_SIDE_ANGLE = (
    -25.0
)  # Over the robot's left shoulder, so the mast does not hide the ball in the guide.
CHASE_TIME_CONSTANT = 0.5

OVERLAY_COLORS = (
    (1.00, 0.85, 0.10, 1),
    (0.20, 0.80, 1.00, 1),
    (1.00, 0.35, 0.75, 1),
    (0.55, 1.00, 0.35, 1),
    (0.75, 0.55, 1.00, 1),
    (1.00, 0.55, 0.20, 1),
    (0.30, 1.00, 0.85, 1),
    (1.00, 1.00, 1.00, 1),
)
MARKER_RADIUS = 0.014
MARKER_HEIGHT = 0.02
HEADING_TICK = 0.045


def yaw_quaternion(angle):
    return np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])


def quaternion_yaw(quaternion):
    w, x, y, z = quaternion
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def add_geom(scene, geom_type, size, position, rgba):
    if scene.ngeom >= scene.maxgeom:
        return None
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        geom_type,
        np.asarray(size, np.float64),
        np.asarray(position, np.float64),
        np.eye(3).ravel(),
        np.asarray(rgba, np.float32),
    )
    geom.emission = 0.6
    geom.castshadow = False
    scene.ngeom += 1
    return geom


def add_connector(scene, geom_type, width, start, end, rgba):
    geom = add_geom(scene, geom_type, np.zeros(3), np.zeros(3), rgba)
    if geom is not None:
        mujoco.mjv_connector(
            geom, geom_type, width, np.asarray(start, np.float64), np.asarray(end, np.float64)
        )


class World:
    def __init__(
        self,
        scene="kickoff",
        seed=0,
        cameras=("overhead", "onboard", "chase", "broadcast"),
        render_size=(320, 240),
    ):
        for camera in cameras:
            if camera not in CAMERAS:
                raise ValueError(f"unknown camera {camera!r}; cameras: {', '.join(CAMERAS)}")
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.cameras = list(cameras)
        self.render_size = tuple(render_size)
        self.renderers = {}
        self.overlay = []
        self.overlay_colors = []

        model = self.model
        self.robot_body = model.body("robot").id
        self.robot_qpos = model.joint("robot").qposadr[0]
        self.robot_qvel = model.joint("robot").dofadr[0]
        self.ball_qpos = model.joint("ball").qposadr[0]
        self.ball_qvel = model.joint("ball").dofadr[0]
        self.wheel_qpos = [
            model.joint("robot_left_wheel").qposadr[0],
            model.joint("robot_right_wheel").qposadr[0],
        ]
        self.wheel_actuators = [model.actuator("left_wheel").id, model.actuator("right_wheel").id]
        self.defender_mocap = model.body("defender").mocapid[0]
        self.lidar_site = model.site("lidar").id
        self.gyro = model.sensor("gyro").adr[0]
        self.accelerometer = model.sensor("accelerometer").adr[0]
        angles = np.arange(LIDAR_RAYS) * 2 * np.pi / LIDAR_RAYS
        self.ray_directions = np.stack(
            [np.cos(angles), np.sin(angles), np.zeros(LIDAR_RAYS)], axis=1
        )

        self.chase = mujoco.MjvCamera()
        self.chase.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.chase.distance = CHASE_DISTANCE
        self.chase.elevation = CHASE_ELEVATION

        self.scene_name = scene
        self.seed = seed
        self.reset()

    @property
    def time(self):
        return self.steps * CONTROL_DT

    def reset(self, scene=None, seed=None):
        """Pick a start for the scene from the seed. Passing None keeps the current scene or seed."""
        if scene is not None:
            self.scene_name = scene
        if seed is not None:
            self.seed = seed
        self.start = sample_scene(self.scene_name, self.seed)
        self.rng = np.random.default_rng([self.seed, 1])
        return self.place(self.start["robot"], self.start["ball"], self.start["defender"])

    def place(self, robot, ball, defender=None):
        """Place the robot, the ball and the defender at rest and restart the clock. A defender of None is hidden under the floor."""
        mujoco.mj_resetData(self.model, self.data)
        x, y, heading = robot
        self.data.qpos[self.robot_qpos : self.robot_qpos + 7] = [
            x,
            y,
            0.0,
            *yaw_quaternion(heading),
        ]
        self.data.qpos[self.ball_qpos : self.ball_qpos + 7] = [
            ball[0],
            ball[1],
            BALL_RADIUS,
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        self.has_defender = defender is not None
        if self.has_defender:
            self.data.mocap_pos[self.defender_mocap] = [defender[0], defender[1], 0.0]
            self.data.mocap_quat[self.defender_mocap] = yaw_quaternion(defender[2])
        else:
            self.data.mocap_pos[self.defender_mocap] = PARKED
        for _ in range(SETTLE_STEPS):
            mujoco.mj_step(self.model, self.data)
        # Once the contacts have settled, start from rest with the encoders and the clock at zero.
        self.data.qvel[:] = 0.0
        self.data.qpos[self.wheel_qpos] = 0.0
        self.data.time = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.command = np.zeros(2)
        self.imu_mean = np.zeros(3)
        self.last_wheels = self.wheel_positions()
        state = self.state()
        self.odometry = state.robot.copy()
        self.snap_chase()
        return state

    def step(self, linear, angular):
        """Drive at the given forward speed and turning rate, clipped to the Burger's limits, for CONTROL_DT, and return the true state."""
        from rockbot_core.motion.diff_drive import saturate

        linear, angular = saturate(float(linear), float(angular))
        left = (linear - angular * WHEEL_SEPARATION / 2) / WHEEL_RADIUS
        right = (linear + angular * WHEEL_SEPARATION / 2) / WHEEL_RADIUS
        self.data.ctrl[self.wheel_actuators] = np.clip(
            [left, right], -WHEEL_SPEED_LIMIT, WHEEL_SPEED_LIMIT
        )
        imu = np.zeros(3)
        for _ in range(STEPS_PER_CONTROL):
            mujoco.mj_step(self.model, self.data)
            imu += self.imu_now()
        self.imu_mean = imu / STEPS_PER_CONTROL
        self.steps += 1
        self.command = np.array([linear, angular])
        self.integrate_odometry()
        self.update_chase()
        return self.state()

    def state(self):
        qpos, qvel = self.data.qpos, self.data.qvel
        heading = quaternion_yaw(qpos[self.robot_qpos + 3 : self.robot_qpos + 7])
        velocity = qvel[self.robot_qvel : self.robot_qvel + 2]
        forward = velocity[0] * np.cos(heading) + velocity[1] * np.sin(heading)
        defender = None
        if self.has_defender:
            position = self.data.mocap_pos[self.defender_mocap]
            defender = np.array(
                [
                    position[0],
                    position[1],
                    quaternion_yaw(self.data.mocap_quat[self.defender_mocap]),
                ]
            )
        return FieldState(
            time=self.time,
            robot=np.array([qpos[self.robot_qpos], qpos[self.robot_qpos + 1], heading]),
            robot_velocity=np.array([forward, qvel[self.robot_qvel + 5]]),
            ball=qpos[self.ball_qpos : self.ball_qpos + 2].copy(),
            ball_velocity=qvel[self.ball_qvel : self.ball_qvel + 2].copy(),
            defender=defender,
        )

    def observe(self):
        """Return the true state with overhead-camera noise added to every pose, standing in for field_tracker."""
        state = self.state()
        state.robot = self.noisy_pose(state.robot)
        state.ball = state.ball + self.rng.normal(0.0, TRACKER_POSITION_NOISE, 2)
        if state.defender is not None:
            state.defender = self.noisy_pose(state.defender)
        return state

    def noisy_pose(self, pose):
        noise = self.rng.normal(
            0.0, [TRACKER_POSITION_NOISE, TRACKER_POSITION_NOISE, TRACKER_ANGLE_NOISE]
        )
        noisy = pose + noise
        noisy[2] = wrap_angle(noisy[2])
        return noisy

    def scored(self):
        return goal_scored(self.data.qpos[self.ball_qpos : self.ball_qpos + 2])

    # Sensors.

    def sensors(self):
        """Return the robot's sensor readings:

        - odom: (x, y, theta) integrated from the wheel encoders
        - imu: (gyro z, accel x, accel y), averaged over the last control step
        - wheel_positions: (left, right) in radians, with 4096 encoder ticks per turn
        - the 360-ray LiDAR scan
        """
        imu = self.imu_mean + self.rng.normal(0.0, [GYRO_NOISE, ACCEL_NOISE, ACCEL_NOISE])
        return {
            "odom": self.odometry.copy(),
            "imu": imu,
            "wheel_positions": self.wheel_positions(),
            "scan": self.scan(),
        }

    def imu_now(self):
        sensordata = self.data.sensordata
        return np.array(
            [
                sensordata[self.gyro + 2],
                sensordata[self.accelerometer],
                sensordata[self.accelerometer + 1],
            ]
        )

    def wheel_positions(self):
        return np.round(self.data.qpos[self.wheel_qpos] / ENCODER_TICK) * ENCODER_TICK

    def integrate_odometry(self):
        wheels = self.wheel_positions()
        left, right = (wheels - self.last_wheels) * WHEEL_RADIUS
        self.last_wheels = wheels
        distance = (left + right) / 2
        turn = (right - left) / WHEEL_SEPARATION
        heading = self.odometry[2] + turn / 2
        self.odometry += [distance * np.cos(heading), distance * np.sin(heading), turn]
        self.odometry[2] = wrap_angle(self.odometry[2])

    def scan(self):
        """Return 360 LiDAR distances, one per degree counterclockwise from the robot's heading, with inf where nothing is in range.

        The LDS-01 sensor scans at 0.18 m above the floor, over the 0.10 m walls and the ball, so on this field it sees the defender but not the walls or the ball.
        """
        origin = self.data.site_xpos[self.lidar_site].copy()
        rotation = self.data.site_xmat[self.lidar_site].reshape(3, 3)
        directions = self.ray_directions @ rotation.T
        geoms = np.zeros(LIDAR_RAYS, np.int32)
        distances = np.zeros(LIDAR_RAYS)
        mujoco.mj_multiRay(
            self.model,
            self.data,
            origin,
            directions.ravel(),
            None,
            True,
            self.robot_body,
            geoms,
            distances,
            None,
            LIDAR_RAYS,
            LIDAR_RANGE[1],
        )
        ranges = distances + self.rng.normal(0.0, LIDAR_NOISE, LIDAR_RAYS)
        ranges[(geoms < 0) | (ranges < LIDAR_RANGE[0]) | (ranges > LIDAR_RANGE[1])] = np.inf
        return ranges

    # Cameras.

    def chase_target(self):
        x, y, heading = self.state().robot
        lookat = np.array(
            [x + CHASE_LEAD * np.cos(heading), y + CHASE_LEAD * np.sin(heading), 0.06]
        )
        return lookat, np.degrees(heading) + CHASE_SIDE_ANGLE

    def snap_chase(self):
        lookat, azimuth = self.chase_target()
        self.chase.lookat[:] = lookat
        self.chase.azimuth = azimuth

    def update_chase(self):
        lookat, azimuth = self.chase_target()
        alpha = 1 - np.exp(-CONTROL_DT / CHASE_TIME_CONSTANT)
        self.chase.lookat[:] = self.chase.lookat + alpha * (lookat - self.chase.lookat)
        turn = (azimuth - self.chase.azimuth + 180) % 360 - 180
        self.chase.azimuth = self.chase.azimuth + alpha * turn

    def renderer(self, width, height):
        if (width, height) not in self.renderers:
            self.renderers[(width, height)] = mujoco.Renderer(self.model, height, width)
        return self.renderers[(width, height)]

    def render(self, camera, width=None, height=None, overlay=True):
        """Render an RGB frame, uint8 with shape (height, width, 3), from one of the named cameras."""
        if camera not in CAMERAS:
            raise ValueError(f"unknown camera {camera!r}; cameras: {', '.join(CAMERAS)}")
        renderer = self.renderer(width or self.render_size[0], height or self.render_size[1])
        renderer.update_scene(self.data, self.chase if camera == "chase" else camera)
        if overlay:
            self.draw_overlay(renderer.scene)
        return renderer.render()

    def set_overlay(self, plans, colors=None):
        """Set the plans to draw as markers in every render. Each is (CHUNK_SIZE, 3) in field coordinates. Pass None to clear them."""
        self.overlay = (
            [] if plans is None else [np.asarray(plan, np.float64).reshape(-1, 3) for plan in plans]
        )
        colors = colors or OVERLAY_COLORS
        self.overlay_colors = []
        for index in range(len(self.overlay)):
            color = tuple(colors[index % len(colors)])
            self.overlay_colors.append(color if len(color) == 4 else (*color, 1.0))

    def draw_overlay(self, scene):
        for plan, color in zip(self.overlay, self.overlay_colors):
            previous = None
            for x, y, heading in plan:
                if not np.all(np.isfinite([x, y, heading])):
                    continue
                point = np.array([x, y, MARKER_HEIGHT])
                tip = point + HEADING_TICK * np.array([np.cos(heading), np.sin(heading), 0.0])
                add_geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, [MARKER_RADIUS] * 3, point, color)
                add_connector(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.004, point, tip, color)
                if previous is not None:
                    add_connector(scene, mujoco.mjtGeom.mjGEOM_LINE, 2.0, previous, point, color)
                previous = point

    def close(self):
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers = {}
