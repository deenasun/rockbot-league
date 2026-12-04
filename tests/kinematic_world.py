"""A simple stand-in for rockbot_core.sim.world.World, with the same methods but no physics engine.

The robot moves exactly like an ideal two-wheeled robot. The ball is pushed by the robot's front guide, which keeps it through gentle turns. Once free, the ball rolls with friction and bounces off the walls, the goal and the defender.

Starts follow the five scenes. They come from rockbot_core.sim.scenes when that module can sample them, and from the ranges below otherwise.
"""

import numpy as np

from rockbot_core.field import (
    BALL_RADIUS,
    CONTROL_DT,
    FIELD_LENGTH,
    FIELD_WIDTH,
    GOAL_DEPTH,
    GOAL_WIDTH,
    ROBOT_RADIUS,
    FieldState,
    goal_scored,
    wrap_angle,
)
from rockbot_core.motion.diff_drive import saturate, unicycle_step, wheel_speeds

SCENES = ("kickoff", "facing_away", "wrong_side", "defender", "corner")
FACE = 0.06
SLACK = 0.02
CAPTURE = 0.075
ARM = 0.06
ROLLING_DECELERATION = 0.3
RESTITUTION = 0.4
SUBSTEPS = 5


def heading_to(start, end):
    return np.arctan2(end[1] - start[1], end[0] - start[0])


def sample_start(scene, rng):
    """Return a start: the robot (x, y, theta), the ball (x, y) and the defender (x, y, theta) or None."""
    defender = None
    if scene == "wrong_side":
        ball = np.array([rng.uniform(-0.4, 0.1), rng.uniform(-0.25, 0.25)])
        direction = np.array([FIELD_LENGTH / 2, 0.0]) - ball
        direction = direction / np.hypot(*direction)
        normal = np.array([-direction[1], direction[0]])
        position = ball + rng.uniform(0.3, 0.5) * direction + rng.uniform(-0.06, 0.06) * normal
        robot = np.array([position[0], position[1], rng.uniform(-np.pi, np.pi)])
        return robot, ball, defender
    if scene == "corner":
        sign = rng.choice([-1.0, 1.0])
        ball = np.array([rng.uniform(-0.3, 0.6), sign * rng.uniform(0.5, 0.62)])
        position = ball + np.array([-rng.uniform(0.3, 0.6), -sign * rng.uniform(0.1, 0.3)])
    else:
        ball = np.array([rng.uniform(-0.2, 0.3), rng.uniform(-0.3, 0.3)])
        if scene == "defender":
            ball[0] = rng.uniform(-0.5, -0.1)
            defender = np.array(
                [rng.uniform(0.4, 0.65), rng.uniform(-0.15, 0.15), np.pi + rng.uniform(-0.3, 0.3)]
            )
        position = ball + np.array([-rng.uniform(0.45, 0.7), rng.uniform(-0.25, 0.25)])
    position = np.clip(position, [-0.85, -0.6], [0.85, 0.6])
    theta = heading_to(position, ball) + rng.uniform(-0.6, 0.6)
    if scene == "facing_away":
        theta = theta + np.pi
    return np.array([position[0], position[1], wrap_angle(theta)]), ball, defender


def scene_start(scene, seed):
    """Use the same starts as the MuJoCo world, from rockbot_core.sim.scenes, when that module is available. Otherwise fall back to sample_start."""
    try:
        from rockbot_core.sim.scenes import sample_scene
    except ImportError:
        return sample_start(scene, np.random.default_rng([seed, 2]))
    start = sample_scene(scene, seed)
    defender = start["defender"]
    return (
        np.asarray(start["robot"], dtype=np.float64),
        np.asarray(start["ball"], dtype=np.float64)[:2],
        None if defender is None else np.asarray(defender, dtype=np.float64),
    )


class KinematicWorld:
    def __init__(
        self, scene="kickoff", seed=0, cameras=(), render_size=(320, 240), noise=(0.005, 0.02)
    ):
        self.scene_name = scene
        self.seed = seed
        self.cameras = list(cameras)
        self.render_size = render_size
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, scene=None, seed=None):
        if scene is not None:
            self.scene_name = scene
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng([self.seed, 3])
        self.robot, self.ball, self.defender = scene_start(self.scene_name, self.seed)
        self.robot_velocity = np.zeros(2)
        self.ball_velocity = np.zeros(2)
        self.wheels = np.zeros(2)
        self.time = 0.0
        return self.state()

    def state(self):
        return FieldState(
            self.time,
            self.robot.copy(),
            self.robot_velocity.copy(),
            self.ball.copy(),
            self.ball_velocity.copy(),
            None if self.defender is None else self.defender.copy(),
        )

    def observe(self):
        state = self.state()
        position_noise, heading_noise = self.noise
        state.robot = state.robot + self.rng.normal(
            0.0, [position_noise, position_noise, heading_noise]
        )
        state.robot[2] = wrap_angle(state.robot[2])
        state.ball = state.ball + self.rng.normal(0.0, position_noise, 2)
        return state

    def sensors(self):
        return {
            "odom": self.robot.copy(),
            "imu": np.array([self.robot_velocity[1], 0.0, 0.0]),
            "wheel_positions": self.wheels.copy(),
            "scan": np.full(360, np.inf),
        }

    def scored(self):
        return goal_scored(self.ball)

    def set_overlay(self, plans, colors=None):
        pass

    def render(self, camera="overhead", width=None, height=None):
        width = width or self.render_size[0]
        height = height or self.render_size[1]
        return np.zeros((height, width, 3), dtype=np.uint8)

    def close(self):
        pass

    def step(self, linear, angular):
        linear, angular = saturate(linear, angular)
        dt = CONTROL_DT / SUBSTEPS
        for _ in range(SUBSTEPS):
            self.roll_ball(dt)
            self.robot = unicycle_step(self.robot, linear, angular, dt)
            self.keep_robot_inside()
            self.push_ball(linear, angular)
            self.keep_ball_inside()
            self.back_off()
        self.robot_velocity = np.array([linear, angular])
        self.wheels = self.wheels + np.array(wheel_speeds(linear, angular)) * CONTROL_DT
        self.time = round(self.time + CONTROL_DT, 6)
        return self.state()

    def ball_in_robot_frame(self):
        cos, sin = np.cos(self.robot[2]), np.sin(self.robot[2])
        dx, dy = self.ball - self.robot[:2]
        return cos * dx + sin * dy, -sin * dx + cos * dy

    def push_ball(self, linear, angular):
        """The guide's V shape centers the ball and its face pushes it. Anywhere else, the round body pushes the ball outward."""
        cos, sin = np.cos(self.robot[2]), np.sin(self.robot[2])
        forward, lateral = self.ball_in_robot_frame()
        seat = FACE + BALL_RADIUS
        velocity_forward = cos * self.ball_velocity[0] + sin * self.ball_velocity[1]
        velocity_lateral = -sin * self.ball_velocity[0] + cos * self.ball_velocity[1]
        if FACE < forward < seat + ARM and abs(lateral) < CAPTURE:
            if forward < seat:
                forward = seat
                velocity_forward = max(velocity_forward, linear - angular * lateral)
            if abs(lateral) > SLACK:
                lateral = np.clip(lateral, -SLACK, SLACK)
                velocity_lateral = angular * forward
            self.ball = self.robot[:2] + np.array(
                [cos * forward - sin * lateral, sin * forward + cos * lateral]
            )
            self.ball_velocity = np.array(
                [
                    cos * velocity_forward - sin * velocity_lateral,
                    sin * velocity_forward + cos * velocity_lateral,
                ]
            )
            return
        offset = self.ball - self.robot[:2]
        distance = np.hypot(*offset)
        if distance < ROBOT_RADIUS + BALL_RADIUS:
            normal = offset / max(distance, 1e-9)
            self.ball = self.robot[:2] + (ROBOT_RADIUS + BALL_RADIUS) * normal
            point = (ROBOT_RADIUS + BALL_RADIUS) * normal
            point_velocity = np.array(
                [linear * cos - angular * point[1], linear * sin + angular * point[0]]
            )
            normal_speed = max(self.ball_velocity @ normal, point_velocity @ normal)
            self.ball_velocity = (
                self.ball_velocity + (normal_speed - self.ball_velocity @ normal) * normal
            )

    def roll_ball(self, dt):
        speed = np.hypot(*self.ball_velocity)
        if speed > 1e-9:
            self.ball_velocity = (
                self.ball_velocity * max(0.0, speed - ROLLING_DECELERATION * dt) / speed
            )
        self.ball = self.ball + self.ball_velocity * dt

    def keep_ball_inside(self):
        x_limit = FIELD_LENGTH / 2 - BALL_RADIUS
        y_limit = FIELD_WIDTH / 2 - BALL_RADIUS
        mouth = GOAL_WIDTH / 2 - BALL_RADIUS
        if abs(self.ball[1]) > y_limit:
            self.ball[1] = np.sign(self.ball[1]) * y_limit
            self.ball_velocity[1] = -RESTITUTION * self.ball_velocity[1]
        if self.ball[0] < -x_limit:
            self.ball[0] = -x_limit
            self.ball_velocity[0] = -RESTITUTION * self.ball_velocity[0]
        if self.ball[0] > x_limit:
            inside_goal = self.ball[0] > FIELD_LENGTH / 2
            if abs(self.ball[1]) > mouth and not inside_goal:
                self.ball[0] = x_limit
                self.ball_velocity[0] = -RESTITUTION * self.ball_velocity[0]
            else:
                if abs(self.ball[1]) > mouth:
                    self.ball[1] = np.sign(self.ball[1]) * mouth
                    self.ball_velocity[1] = -RESTITUTION * self.ball_velocity[1]
                if self.ball[0] > FIELD_LENGTH / 2 + GOAL_DEPTH - BALL_RADIUS:
                    self.ball[0] = FIELD_LENGTH / 2 + GOAL_DEPTH - BALL_RADIUS
                    self.ball_velocity[0] = -RESTITUTION * self.ball_velocity[0]
        if self.defender is not None:
            offset = self.ball - self.defender[:2]
            distance = np.hypot(*offset)
            if distance < ROBOT_RADIUS + BALL_RADIUS:
                normal = offset / max(distance, 1e-9)
                self.ball = self.defender[:2] + (ROBOT_RADIUS + BALL_RADIUS) * normal
                normal_speed = self.ball_velocity @ normal
                if normal_speed < 0:
                    self.ball_velocity = (
                        self.ball_velocity - (1 + RESTITUTION) * normal_speed * normal
                    )

    def keep_robot_inside(self):
        end = FIELD_LENGTH / 2
        mouth = GOAL_WIDTH / 2
        self.robot[1] = np.clip(
            self.robot[1], -(FIELD_WIDTH / 2 - ROBOT_RADIUS), FIELD_WIDTH / 2 - ROBOT_RADIUS
        )
        self.robot[0] = max(self.robot[0], -(end - ROBOT_RADIUS))
        if abs(self.robot[1]) >= mouth:
            self.robot[0] = min(self.robot[0], end - ROBOT_RADIUS)
        elif self.robot[0] > end:
            self.robot[0] = min(self.robot[0], end + GOAL_DEPTH - ROBOT_RADIUS)
            self.robot[1] = np.clip(self.robot[1], -(mouth - ROBOT_RADIUS), mouth - ROBOT_RADIUS)
        for post in (np.array([end, mouth]), np.array([end, -mouth])):
            offset = self.robot[:2] - post
            distance = np.hypot(*offset)
            if distance < ROBOT_RADIUS:
                self.robot[:2] = post + ROBOT_RADIUS * offset / max(distance, 1e-9)
        if self.defender is not None:
            offset = self.robot[:2] - self.defender[:2]
            distance = np.hypot(*offset)
            if distance < 2 * ROBOT_RADIUS:
                self.robot[:2] = self.defender[:2] + 2 * ROBOT_RADIUS * offset / max(distance, 1e-9)

    def back_off(self):
        """If the ball is trapped between the robot and a wall, the robot stops instead of driving through the ball."""
        forward, lateral = self.ball_in_robot_frame()
        seat = FACE + BALL_RADIUS
        heading = np.array([np.cos(self.robot[2]), np.sin(self.robot[2])])
        if FACE < forward < seat - 1e-6 and abs(lateral) < CAPTURE:
            self.robot[:2] = self.robot[:2] - (seat - forward) * heading
            return
        offset = self.ball - self.robot[:2]
        distance = np.hypot(*offset)
        if (
            not (FACE < forward and abs(lateral) < CAPTURE)
            and distance < ROBOT_RADIUS + BALL_RADIUS - 1e-6
        ):
            self.robot[:2] = self.ball - (ROBOT_RADIUS + BALL_RADIUS) * offset / max(distance, 1e-9)
