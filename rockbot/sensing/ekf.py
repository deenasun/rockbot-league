"""Extended Kalman filter for the robot pose (x, y, theta) in the field frame.

predict() integrates the wheel odometry speed and the IMU yaw rate; update() corrects with the overhead tag pose.
Between tags the pose runs on odometry alone and the covariance grows, so dropped frames are survivable.
"""

import numpy as np

from rockbot.field import wrap_angle


class RobotEKF:
    def __init__(self, position_drift=0.02, heading_drift=0.03, position_noise=0.01, heading_noise=0.05,
                 gate=16.0, max_rejections=5):
        self.position_drift = position_drift    # m per sqrt(s) of odometry error
        self.heading_drift = heading_drift      # rad per sqrt(s) of gyro error
        self.measurement_noise = np.diag([position_noise ** 2, position_noise ** 2, heading_noise ** 2])
        self.gate = gate                        # chi-square, 3 dof, about 99.9 percent
        self.max_rejections = max_rejections
        self.pose = None
        self.covariance = None
        self.rejections = 0

    @property
    def initialized(self):
        return self.pose is not None

    def reset(self, pose, covariance=None):
        self.pose = np.array(pose, dtype=np.float64)
        self.pose[2] = wrap_angle(self.pose[2])
        if covariance is None:
            covariance = self.measurement_noise
        self.covariance = np.array(covariance, dtype=np.float64)
        self.rejections = 0

    def predict(self, speed, yaw_rate, dt):
        if self.pose is None or dt <= 0:
            return
        x, y, theta = self.pose
        heading = theta + 0.5 * yaw_rate * dt
        self.pose = np.array([
            x + speed * np.cos(heading) * dt,
            y + speed * np.sin(heading) * dt,
            wrap_angle(theta + yaw_rate * dt),
        ])
        jacobian = np.array([
            [1.0, 0.0, -speed * np.sin(heading) * dt],
            [0.0, 1.0, speed * np.cos(heading) * dt],
            [0.0, 0.0, 1.0],
        ])
        process = np.diag([self.position_drift ** 2, self.position_drift ** 2, self.heading_drift ** 2]) * dt
        self.covariance = jacobian @ self.covariance @ jacobian.T + process

    def update(self, measured_pose):
        """Fuse one tag pose. Returns False when the pose is rejected as an outlier."""
        measured_pose = np.asarray(measured_pose, dtype=np.float64)
        if self.pose is None:
            self.reset(measured_pose)
            return True
        innovation = measured_pose - self.pose
        innovation[2] = wrap_angle(innovation[2])
        innovation_covariance = self.covariance + self.measurement_noise
        distance = innovation @ np.linalg.solve(innovation_covariance, innovation)
        if distance > self.gate:
            self.rejections += 1
            if self.rejections >= self.max_rejections:
                self.reset(measured_pose)
                return True
            return False
        self.rejections = 0
        gain = self.covariance @ np.linalg.inv(innovation_covariance)
        self.pose = self.pose + gain @ innovation
        self.pose[2] = wrap_angle(self.pose[2])
        covariance = (np.eye(3) - gain) @ self.covariance
        self.covariance = 0.5 * (covariance + covariance.T)
        return True
