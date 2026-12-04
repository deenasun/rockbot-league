"""Kanayama tracking controller (Kanayama, Kimura, Miyazaki and Noguchi, ICRA 1990) over a waypoint chunk.

The reference pose and its feedforward (v_r, w_r) are interpolated in time along the chunk, starting from the pose
where the chunk was planned. With the error (e_x, e_y, e_theta) taken in the robot frame,

    v = v_r cos(e_theta) + k_x e_x
    w = w_r + v_r k_y e_y + (|v_r| k_theta + k_turn) sin(e_theta)

The k_turn term keeps the heading converging when v_r = 0 (turning in place). It only adds -k_turn sin^2(e_theta) / k_y
to the derivative of Kanayama's Lyapunov function, so the stability argument still holds.
"""

import numpy as np

from rockbot.field import WAYPOINT_DT, wrap_angle
from rockbot.motion.diff_drive import saturate

K_X = 4.0
K_Y = 300.0
K_THETA = 30.0
K_TURN = 3.0


class KanayamaTracker:
    def __init__(self, k_x=K_X, k_y=K_Y, k_theta=K_THETA, k_turn=K_TURN, waypoint_dt=WAYPOINT_DT):
        self.k_x = k_x
        self.k_y = k_y
        self.k_theta = k_theta
        self.k_turn = k_turn
        self.waypoint_dt = waypoint_dt
        self.poses = None
        self.start_time = 0.0

    def set_chunk(self, start_pose, waypoints, start_time):
        """Track start_pose at start_time, then waypoints[k] at start_time + (k + 1) * waypoint_dt."""
        start_pose = np.asarray(start_pose, dtype=np.float64)[:3]
        waypoints = np.asarray(waypoints, dtype=np.float64)[:, :3]
        self.poses = np.vstack([start_pose[None], waypoints])
        self.start_time = start_time

    def reference(self, time):
        """Reference pose and feedforward (v_r, w_r) at time. Past the last waypoint it holds that pose."""
        elapsed = max(time - self.start_time, 0.0)
        segment = int(elapsed // self.waypoint_dt)
        if segment >= len(self.poses) - 1:
            return self.poses[-1].copy(), 0.0, 0.0
        fraction = elapsed / self.waypoint_dt - segment
        start, end = self.poses[segment], self.poses[segment + 1]
        turn = wrap_angle(end[2] - start[2])
        step = end[:2] - start[:2]
        position = start[:2] + fraction * step
        heading = wrap_angle(start[2] + fraction * turn)
        middle = start[2] + turn / 2
        linear = (step[0] * np.cos(middle) + step[1] * np.sin(middle)) / self.waypoint_dt
        angular = turn / self.waypoint_dt
        return np.array([position[0], position[1], heading]), linear, angular

    def error(self, pose, reference):
        dx = reference[0] - pose[0]
        dy = reference[1] - pose[1]
        error_x = np.cos(pose[2]) * dx + np.sin(pose[2]) * dy
        error_y = -np.sin(pose[2]) * dx + np.cos(pose[2]) * dy
        error_theta = wrap_angle(reference[2] - pose[2])
        return error_x, error_y, error_theta

    def command(self, pose, time):
        """Saturated body twist (v, w) for the robot at pose."""
        if self.poses is None:
            return 0.0, 0.0
        reference, linear_reference, angular_reference = self.reference(time)
        error_x, error_y, error_theta = self.error(pose, reference)
        linear = linear_reference * np.cos(error_theta) + self.k_x * error_x
        angular = (angular_reference + linear_reference * self.k_y * error_y
                   + (abs(linear_reference) * self.k_theta + self.k_turn) * np.sin(error_theta))
        return saturate(linear, angular)
