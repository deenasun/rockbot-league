"""Check planned paths and turn them into velocity commands. The robot stops whenever an input is missing or invalid."""

import math

import numpy as np

from .geometry import integrate, wrap
from .motion.diff_drive import saturate
from .motion.kanayama import tracking_twist
from .types import Command, Pose2D, Trajectory


def sample_trajectory(plan, elapsed):
    """Find where the plan expects the robot to be `elapsed` seconds after the observation it was planned from.

    Returns that pose and the forward and turning speeds (v, w) needed to follow the plan at that moment.
    """
    t = max(0.0, elapsed)
    if t >= len(plan.poses) * plan.dt:
        return plan.poses[-1], 0.0, 0.0
    index = int(t / plan.dt)
    a = plan.start if index == 0 else plan.poses[index - 1]
    b = plan.poses[index]
    fraction = (t - index * plan.dt) / plan.dt
    dtheta = wrap(b.theta - a.theta)
    mid = a.theta + 0.5 * dtheta
    chord = (b.x - a.x) * math.cos(mid) + (b.y - a.y) * math.sin(mid)
    sinc = 1.0 if abs(dtheta) < 1e-9 else math.sin(dtheta / 2) / (dtheta / 2)
    v, w = chord / (sinc * plan.dt), dtheta / plan.dt
    pose = integrate(a, v, w, fraction * plan.dt)
    endpoint = integrate(a, v, w, plan.dt)
    pose = Pose2D(
        pose.x + fraction * (b.x - endpoint.x), pose.y + fraction * (b.y - endpoint.y), pose.theta
    )
    return pose, v, w


ESCAPE = 0.005  # meters: a robot already too close to an obstacle moves only along paths that stay within this of its present distance from it, or farther


def fresh(stamp, now, timeout):
    return math.isfinite(stamp) and math.isfinite(now) and 0 <= now - stamp <= timeout


def outside_goal(hits, robot, goal, margin):
    """Drop LiDAR points that fall on the goal: its posts, legs and net, behind or within `margin` of the goal line and between the posts plus `margin`.

    The goal's position is known from the field calibration, and the footprint checks already keep the robot off its frame. On Lemon (Dec 6) the LiDAR saw the real goal's frame as an obstacle and stopped every push about 25 cm short of the mouth.
    """
    if len(hits) == 0 or goal is None:
        return hits
    c, s = math.cos(robot.theta), math.sin(robot.theta)
    field = np.column_stack(
        [robot.x + c * hits[:, 0] - s * hits[:, 1], robot.y + s * hits[:, 0] + c * hits[:, 1]]
    )
    posts = np.asarray(goal, float)
    center = posts.mean(axis=0)
    tangent = posts[1] - posts[0]
    half_width = np.linalg.norm(tangent) / 2
    tangent = tangent / (2 * half_width)
    normal = np.array([tangent[1], -tangent[0]])
    if np.dot(normal, -center) > 0:
        normal = -normal  # point from the field center into the goal
    offset = field - center
    on_goal = (offset @ normal > -margin) & (np.abs(offset @ tangent) < half_width + margin)
    return hits[~on_goal]


def inside_walls(hits, robot, limits):
    """Drop LiDAR points on or beyond the field walls: further from the field's center than its half-size less `limits.wall_scan_margin`.

    The walls' positions are known from the field calibration, and the footprint checks already keep the robot off them. On Lemon (Dec 9) a robot in a corner,
    facing a ball in the middle of a valid field, would not move at all, which is what a LiDAR that sees the walls within the obstacle radius does.
    """
    if len(hits) == 0:
        return hits
    c, s = math.cos(robot.theta), math.sin(robot.theta)
    x = robot.x + c * hits[:, 0] - s * hits[:, 1]
    y = robot.y + s * hits[:, 0] + c * hits[:, 1]
    margin = limits.wall_scan_margin
    inside = (np.abs(x) < limits.field_width / 2 - margin) & (np.abs(y) < limits.field_height / 2 - margin)
    return hits[inside]


def checked_plan(propose, state, limits, fallback, name):
    """Check a planner's proposal and use `fallback` instead if the check fails.

    `propose()` returns eight (x, y, heading) poses. The function returns the trajectory to follow and the reason the proposal was rejected, which is an empty string when it was accepted.
    """
    try:
        poses = np.asarray(propose(), float)
        if poses.shape != (8, 3) or not np.isfinite(poses).all():
            raise ValueError("expected eight finite poses")
        plan = Trajectory(
            state.stamp,
            state.robot,
            tuple(Pose2D(*p) for p in poses),
            planner=name,
            frame=state.frame,
        )
        rejection = validate_trajectory(plan, state, state.stamp, limits)
    except (ValueError, RuntimeError) as exc:
        rejection = str(exc) or type(exc).__name__
    if rejection:
        return fallback.plan(state), rejection
    return plan, ""


def validate_trajectory(plan, state, now, limits):
    if state is None or not state.valid or not state.finite():
        return "invalid state"
    if not fresh(state.stamp, now, limits.state_timeout):
        return "stale or future state"
    if not fresh(state.robot_observed_stamp, now, limits.robot_prediction_timeout) or not fresh(
        state.ball_observed_stamp, now, limits.ball_prediction_timeout
    ):
        return "stale or future observation"
    if not limits.contains(state.robot, state.goal, footprint=False):
        return "robot outside field"
    if plan is None:
        return "missing plan"
    if plan.frame != state.frame:
        return "frame mismatch"
    if not fresh(plan.stamp, now, limits.plan_timeout):
        return "stale or future plan"
    if len(plan.poses) != 8 or not math.isfinite(plan.dt) or abs(plan.dt - 0.25) > 1e-6:
        return "expected eight poses at 0.25 seconds"

    def depths(p):
        return limits.footprint_depths(p, state.goal, state.defender)

    # If the robot's outline already overlaps a safety margin, the plan may move it out of the margin but never further in.
    previous = plan.start
    for p in (plan.start, *plan.poses):
        if not all(math.isfinite(v) for v in (p.x, p.y, p.theta)):
            return "nonfinite waypoint"
    reference = depths(state.robot)
    for p in plan.poses:
        if depths(p)[0] > max(reference[0], depths(previous)[0]) + 1e-3:
            return "waypoint footprint outside field"
        previous = p
    previous = plan.start
    for p in plan.poses:
        dx, dy = p.x - previous.x, p.y - previous.y
        turn = wrap(p.theta - previous.theta)
        # Waypoints may go up to plan_speed_tolerance over the speed limits, because the commands sent while following them are clipped to the limits anyway.
        tolerance = 1 + limits.plan_speed_tolerance
        if math.hypot(dx, dy) > limits.max_linear * tolerance * plan.dt + 1e-6:
            return "excessive waypoint speed"
        if abs(turn) > limits.max_angular * tolerance * plan.dt + 1e-6:
            return "excessive waypoint turn rate"
        mid = previous.theta + turn / 2
        lateral = -math.sin(mid) * dx + math.cos(mid) * dy
        forward = math.cos(mid) * dx + math.sin(mid) * dy
        if abs(lateral) > limits.max_lateral_step:
            return "nonholonomic segment"
        sinc = 1.0 if abs(turn) < 1e-9 else math.sin(turn / 2) / (turn / 2)
        v, w = forward / (sinc * plan.dt), turn / plan.dt
        if (
            max(abs(v - w * limits.wheel_separation / 2), abs(v + w * limits.wheel_separation / 2))
            > limits.max_linear * tolerance + 1e-6
        ):
            return "excessive wheel speed"
        start = np.maximum(depths(previous), reference)
        for fraction in np.linspace(0, 1, 11)[1:]:
            wall, defender = depths(integrate(previous, v, w, fraction * plan.dt))
            if wall > start[0] + 1e-3:
                return "swept footprint outside field"
            if defender > start[1] + 1e-3:
                return "defender on planned path"
        previous = p
    reference, _, _ = sample_trajectory(plan, now - plan.stamp)
    if math.hypot(state.robot.x - reference.x, state.robot.y - reference.y) > 0.12:
        return "discontinuous replacement position"
    if abs(wrap(reference.theta - state.robot.theta)) > 0.5:
        return "discontinuous replacement heading"
    return ""


class Navigator:
    def __init__(self, limits, escape=False):
        self.limits = limits
        self.escape = escape  # let a robot already too close to something move away from it (see step); off, it stops as it always has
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
        hits = outside_goal(hits, r, state.goal, limits.goal_scan_margin)
        hits = inside_walls(hits, r, limits)
        # Grow the robot's radius by the farthest it could have driven since the scan was taken, to stay on the safe side.
        inflation = limits.robot_radius + limits.margin + limits.max_linear * (now - scan.stamp)
        c, s = math.cos(r.theta), math.sin(r.theta)

        def gap(pose):
            if not len(hits):
                return math.inf
            dx, dy = pose.x - r.x, pose.y - r.y
            in_base = (c * dx + s * dy, -s * dx + c * dy)
            return float(np.min(np.linalg.norm(hits - in_base, axis=1)))

        # A robot already closer than `inflation` to something (it was put beside the robot, or came out of one of the LiDAR's blind spots) may still move,
        # as long as it gets no closer: on Lemon (Dec 9, IMG_1128) a robot next to a water bottle refused every command, backing away included, for 20 s.
        limit = min(inflation, gap(r) - ESCAPE) if self.escape else inflation

        def obstructed(pose):
            return gap(pose) <= limit

        if not self.escape and obstructed(r):
            return self._stop("obstacle at robot footprint", now)
        # Check points every 0.05 s along the path, not only the waypoints, so an obstacle between two waypoints is caught.
        elapsed = now - plan.stamp
        for t in np.arange(elapsed, 2.001, 0.05):
            pose, _, _ = sample_trajectory(plan, t)
            if obstructed(pose):
                return self._stop("obstacle on planned path", now)
        target, v, w = sample_trajectory(plan, elapsed)
        v, w = saturate(*tracking_twist(r, target, v, w), limits)
        dt = limits.control_dt if self.last_time is None else now - self.last_time
        if not math.isfinite(dt) or dt <= 0:
            return self._stop("nonmonotonic control clock", now)
        dt = min(dt, limits.control_dt * 2)
        dv, dw = v - self.last.linear, w - self.last.angular
        scale = max(
            1.0, abs(dv) / (limits.linear_accel * dt), abs(dw) / (limits.angular_accel * dt)
        )
        v, w = saturate(self.last.linear + dv / scale, self.last.angular + dw / scale, limits)
        for horizon in (0.05, 0.1, 0.2, 0.3):
            predicted = integrate(r, v, w, horizon)
            deeper = np.subtract(
                limits.footprint_depths(predicted, state.goal, state.defender),
                limits.footprint_depths(r, state.goal, state.defender),
            )
            if np.any(deeper > 1e-3) or obstructed(predicted):
                return self._stop("command crosses boundary or obstacle", now)
        self.last, self.last_time = Command(v, w), now
        return self.last
