"""A hand-written planner: get behind the ball, line up with the goal, then push. It needs no Nav2 or trained model."""

import math

import numpy as np

from .geometry import integrate, wrap
from .motion.diff_drive import saturate
from .types import Pose2D, Trajectory


class GeometricPlanner:
    def __init__(self, limits, staging_distance=0.28, ball_clearance=0.23, ball_radius=0.05):
        self.limits = limits
        self.staging_distance = staging_distance
        self.ball_clearance = ball_clearance
        self.ball_radius = ball_radius

    def plan(self, state):
        if not state.valid or not state.finite():
            raise ValueError("valid finite state required")
        ball = np.asarray(state.ball)
        goal_center = np.mean(state.goal, axis=0)
        tangent = np.asarray(state.goal[1]) - state.goal[0]
        width = np.linalg.norm(tangent)
        if width <= 2 * self.ball_radius:
            raise ValueError("goal mouth is narrower than the ball")
        tangent = tangent / width
        normal = np.array([tangent[1], -tangent[0]])
        along = np.dot(ball - state.goal[0], tangent)
        if np.dot(ball - goal_center, normal) >= self.ball_radius:
            return self._hold(
                state,
                "scored"
                if self.ball_radius <= along <= width - self.ball_radius
                else "past_goal_outside_mouth",
            )
        # Aim past the goal line, so getting the ball close to the goal is never mistaken for scoring.
        goal = goal_center + normal * (self.ball_radius + 0.1)
        delta = goal - ball
        distance = np.linalg.norm(delta)
        if distance < 0.03:
            return self._hold(state, "at_goal")
        u = delta / distance
        behind = ball - self.staging_distance * u
        if not self.limits.contains(Pose2D(*behind, 0), state.goal):
            return self._hold(state, "staging_outside_field")
        p = state.robot
        poses = []
        phase = "approach"
        for _ in range(8):
            xy = np.array([p.x, p.y])
            rel = xy - ball
            lateral = rel[0] * u[1] - rel[1] * u[0]
            heading = math.atan2(u[1], u[0])
            aligned = np.dot(rel, u) < 0 and abs(lateral) < 0.045
            if phase == "push":
                # The ball will move while the robot pushes it. Keep pushing for this short plan and
                # decide again at the next observation.
                target = goal
            elif aligned and np.linalg.norm(xy - behind) < 0.06:
                if abs(wrap(heading - p.theta)) < 0.15:
                    phase, target = "push", goal
                else:
                    phase, target = "align", behind
            elif (
                aligned
                and np.linalg.norm(rel) < self.staging_distance
                and abs(wrap(heading - p.theta)) < 0.2
            ):
                phase, target = "push", goal
            else:
                phase, target = "approach", behind
                segment = behind - xy
                if np.dot(segment, segment) > 1e-9:
                    fraction = np.clip(np.dot(ball - xy, segment) / np.dot(segment, segment), 0, 1)
                    clearance = np.linalg.norm(xy + fraction * segment - ball)
                    if clearance < self.ball_clearance:
                        side = np.array([-u[1], u[0]])
                        longitudinal = float(np.dot(rel, u))
                        # First move sideways, staying on the robot's side of the ball. Driving straight to
                        # a point behind the ball could cut through the ball.
                        route_x = (
                            max(longitudinal, self.ball_clearance + 0.02)
                            if abs(lateral) < self.ball_clearance + 0.07 and longitudinal > -0.05
                            else -self.staging_distance
                        )
                        candidates = [ball + sign * 0.4 * side + route_x * u for sign in (-1, 1)]
                        candidates = [
                            c for c in candidates if self.limits.contains(Pose2D(*c, 0), state.goal)
                        ]
                        if not candidates:
                            return self._hold(state, "no_staging_route")
                        target = min(candidates, key=lambda c: np.linalg.norm(c - xy))
            vector = target - xy
            desired = heading if phase == "align" else math.atan2(vector[1], vector[0])
            error = wrap(desired - p.theta)
            # Turn in place first, then drive, so every step is a motion a two-wheeled robot can actually make.
            angular = float(
                np.clip(error / 0.25, -self.limits.max_angular, self.limits.max_angular)
            )
            linear = min(self.limits.max_linear, np.linalg.norm(vector) / 0.25)
            if abs(error) > 0.12 or phase == "align":
                linear = 0.0
            linear, angular = saturate(linear, angular, self.limits)
            candidate = integrate(p, linear, angular, 0.25)
            if not self.limits.contains(candidate, state.goal):
                candidate = p
            if phase != "push" and math.hypot(candidate.x - ball[0], candidate.y - ball[1]) < min(
                self.ball_clearance, math.hypot(p.x - ball[0], p.y - ball[1]) - 1e-6
            ):
                candidate = p
            poses.append(candidate)
            p = candidate
        return Trajectory(
            state.stamp, state.robot, tuple(poses), planner=f"geometric:{phase}", frame=state.frame
        )

    @staticmethod
    def _hold(state, reason):
        return Trajectory(
            state.stamp,
            state.robot,
            (state.robot,) * 8,
            planner=f"geometric:{reason}",
            frame=state.frame,
        )
