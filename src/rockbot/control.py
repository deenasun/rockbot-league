"""Timed path validation and stop-on-invalid-input velocity control."""

import math

import numpy as np

from .geometry import integrate, wrap
from .types import Command, Pose2D


def sample_trajectory(plan, elapsed):
    """Interpolate in observation time; return pose and body feedforward v/w."""
    t = max(0.0, elapsed)
    if t >= len(plan.poses) * plan.dt:
        return plan.poses[-1], 0.0, 0.0
    index = int(t / plan.dt)
    a = plan.start if index == 0 else plan.poses[index - 1]
    b = plan.poses[index]
    fraction = (t - index * plan.dt) / plan.dt
    dtheta = wrap(b.theta - a.theta)
    pose = Pose2D(
        a.x + fraction * (b.x - a.x),
        a.y + fraction * (b.y - a.y),
        wrap(a.theta + fraction * dtheta),
    )
    mid = a.theta + 0.5 * dtheta
    v = ((b.x - a.x) * math.cos(mid) + (b.y - a.y) * math.sin(mid)) / plan.dt
    return pose, v, dtheta / plan.dt


def fresh(stamp, now, timeout):
    return math.isfinite(stamp) and math.isfinite(now) and 0 <= now - stamp <= timeout


def validate_trajectory(plan, state, now, limits):
    if state is None or not state.valid or not state.finite():
        return "invalid state"
    if not fresh(state.stamp, now, limits.state_timeout):
        return "stale or future state"
    if not limits.contains(state.robot):
        return "robot outside field footprint limits"
    if plan is None:
        return "missing plan"
    if plan.frame != state.frame:
        return "frame mismatch"
    if not fresh(plan.stamp, now, limits.plan_timeout):
        return "stale or future plan"
    if len(plan.poses) != 8 or not math.isfinite(plan.dt) or abs(plan.dt - 0.25) > 1e-6:
        return "expected eight poses at 0.25 seconds"
    previous = plan.start
    for p in (plan.start, *plan.poses):
        if not all(math.isfinite(v) for v in (p.x, p.y, p.theta)):
            return "nonfinite waypoint"
        if not limits.contains(p):
            return "waypoint footprint outside field"
    for p in plan.poses:
        dx, dy = p.x - previous.x, p.y - previous.y
        turn = wrap(p.theta - previous.theta)
        if math.hypot(dx, dy) > limits.max_linear * plan.dt + 1e-6:
            return "excessive waypoint speed"
        if abs(turn) > limits.max_angular * plan.dt + 1e-6:
            return "excessive waypoint turn rate"
        mid = previous.theta + turn / 2
        lateral = -math.sin(mid) * dx + math.cos(mid) * dy
        forward = math.cos(mid) * dx + math.sin(mid) * dy
        if abs(lateral) > 0.003 or forward < -1e-5:
            return "nonholonomic or reverse segment"
        previous = p
    reference, _, _ = sample_trajectory(plan, now - plan.stamp)
    if math.hypot(state.robot.x - reference.x, state.robot.y - reference.y) > 0.12:
        return "discontinuous replacement position"
    if abs(wrap(reference.theta - state.robot.theta)) > 0.5:
        return "discontinuous replacement heading"
    return ""


class Navigator:
    def __init__(self, limits):
        self.limits = limits
        self.last = Command()
        self.last_time = None
        self.latest_stamps = {}
        self.regressed = set()

    def accept_timestamp(self, stream, stamp):
        previous = self.latest_stamps.get(stream, -math.inf)
        if not math.isfinite(stamp) or stamp < previous:
            self.regressed.add(stream)
            return False
        if stream in self.regressed and stamp <= previous:
            return False
        self.latest_stamps[stream] = stamp
        self.regressed.discard(stream)
        return True

    def _stop(self, reason, now):
        self.last = Command(reason=reason)
        self.last_time = now
        return self.last

    def step(self, state, plan, scan, now, estop=False):
        limits = self.limits
        if estop:
            return self._stop("emergency stop", now)
        accepted = [
            self.accept_timestamp(name, value.stamp)
            for name, value in [("state", state), ("plan", plan), ("scan", scan)]
            if value is not None
        ]
        if not all(accepted):
            return self._stop("regressed input timestamp; waiting for new observations", now)
        reason = validate_trajectory(plan, state, now, limits)
        if reason:
            return self._stop(reason, now)
        if scan is None or not scan.valid or not fresh(scan.stamp, now, limits.scan_timeout):
            return self._stop("missing, stale or invalid scan", now)
        hits = np.asarray(scan.points, float).reshape(-1, 2)
        if not np.isfinite(hits).all():
            return self._stop("nonfinite scan point", now)
        r = state.robot
        # Conservative inflation covers some motion since the scan was taken.
        inflation = limits.robot_radius + limits.margin + limits.max_linear * (now - scan.stamp)
        c, s = math.cos(r.theta), math.sin(r.theta)

        def obstructed(pose):
            dx, dy = pose.x - r.x, pose.y - r.y
            in_base = (c * dx + s * dy, -s * dx + c * dy)
            return len(hits) and np.any(np.linalg.norm(hits - in_base, axis=1) <= inflation)

        if obstructed(r):
            return self._stop("obstacle at robot footprint", now)
        # Validate swept path, not just sparse endpoints.
        elapsed = now - plan.stamp
        for t in np.arange(elapsed, 2.001, 0.05):
            pose, _, _ = sample_trajectory(plan, t)
            if obstructed(pose):
                return self._stop("obstacle on planned path", now)
        target, v, w = sample_trajectory(plan, elapsed + 0.1)
        dx, dy = target.x - r.x, target.y - r.y
        forward, lateral = c * dx + s * dy, -s * dx + c * dy
        yaw_error = wrap(target.theta - r.theta)
        v = float(np.clip(v + 1.2 * forward, 0.0, limits.max_linear))
        w = float(np.clip(w + 4 * lateral + 2 * yaw_error, -limits.max_angular, limits.max_angular))
        dt = limits.control_dt if self.last_time is None else now - self.last_time
        if not math.isfinite(dt) or dt <= 0:
            return self._stop("nonmonotonic control clock", now)
        dt = min(dt, limits.control_dt * 2)
        v = float(
            np.clip(
                v,
                self.last.linear - limits.linear_accel * dt,
                self.last.linear + limits.linear_accel * dt,
            )
        )
        w = float(
            np.clip(
                w,
                self.last.angular - limits.angular_accel * dt,
                self.last.angular + limits.angular_accel * dt,
            )
        )
        for horizon in (0.05, 0.1, 0.2, 0.3):
            predicted = integrate(r, v, w, horizon)
            if not limits.contains(predicted) or obstructed(predicted):
                return self._stop("command crosses boundary or obstacle", now)
        self.last, self.last_time = Command(v, w), now
        return self.last
