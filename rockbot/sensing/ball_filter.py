"""Kalman filter for the ball: state x, y, vx, vy in the field frame.

Constant velocity with rolling friction: the velocity decays as exp(-friction * t) between measurements,
which keeps the model linear. The overhead camera measures position only.
"""

import numpy as np


class BallFilter:
    def __init__(self, friction=0.5, position_noise=0.01, acceleration_noise=0.3, gate=13.8, max_rejections=5):
        self.friction = friction                  # 1/s
        self.position_noise = position_noise      # m
        self.acceleration_noise = acceleration_noise   # m/s^2 per sqrt(Hz), covers pushes and bounces
        self.gate = gate                          # chi-square, 2 dof, about 99.9 percent
        self.max_rejections = max_rejections
        self.state = None
        self.covariance = None
        self.rejections = 0

    @property
    def initialized(self):
        return self.state is not None

    @property
    def position(self):
        return self.state[:2].copy()

    @property
    def velocity(self):
        return self.state[2:].copy()

    def reset(self, position, velocity=(0.0, 0.0)):
        self.state = np.array([position[0], position[1], velocity[0], velocity[1]], dtype=np.float64)
        self.covariance = np.diag([self.position_noise ** 2, self.position_noise ** 2, 0.5 ** 2, 0.5 ** 2])
        self.rejections = 0

    def decay(self, dt):
        """Velocity factor and distance factor over dt: v -> a v, p -> p + b v."""
        a = np.exp(-self.friction * dt)
        b = (1.0 - a) / self.friction if self.friction > 0 else dt
        return a, b

    def predict(self, dt):
        if self.state is None or dt <= 0:
            return
        a, b = self.decay(dt)
        transition = np.array([
            [1.0, 0.0, b, 0.0],
            [0.0, 1.0, 0.0, b],
            [0.0, 0.0, a, 0.0],
            [0.0, 0.0, 0.0, a],
        ])
        q = self.acceleration_noise ** 2
        axis = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        process = np.zeros((4, 4))
        process[np.ix_([0, 2], [0, 2])] = axis
        process[np.ix_([1, 3], [1, 3])] = axis
        self.state = transition @ self.state
        self.covariance = transition @ self.covariance @ transition.T + process

    def update(self, measured_position):
        """Fuse one camera position. Returns False when it is rejected as an outlier."""
        measured_position = np.asarray(measured_position, dtype=np.float64)
        if self.state is None:
            self.reset(measured_position)
            return True
        observation = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        innovation = measured_position - self.state[:2]
        innovation_covariance = self.covariance[:2, :2] + np.eye(2) * self.position_noise ** 2
        distance = innovation @ np.linalg.solve(innovation_covariance, innovation)
        if distance > self.gate:
            self.rejections += 1
            if self.rejections >= self.max_rejections:
                self.reset(measured_position)
                return True
            return False
        self.rejections = 0
        gain = self.covariance @ observation.T @ np.linalg.inv(innovation_covariance)
        self.state = self.state + gain @ innovation
        covariance = (np.eye(4) - gain @ observation) @ self.covariance
        self.covariance = 0.5 * (covariance + covariance.T)
        return True

    def predicted_position(self, horizon):
        """Where the ball will be after horizon seconds if nothing touches it."""
        _, b = self.decay(horizon)
        return self.state[:2] + b * self.state[2:]

    def predicted_velocity(self, horizon):
        a, _ = self.decay(horizon)
        return a * self.state[2:]
