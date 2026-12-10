"""What the LiDAR sees on the field, kept for the planner, and a small search for a way around it.

On Lemon (Dec 9, IMG_1128) a water bottle on the field froze the robot for up to a minute at a time. The planner did not know about the bottle and kept
proposing plans through it, and the navigator, which stops for anything within the robot's radius of the next 2 s of path, vetoed every one. These let the
planner see the points the navigator sees, drop the plans the navigator would stop, and find a way around when the flow model offers none.
"""
import math

import numpy as np

from ..control import inside_walls, outside_goal, sample_trajectory
from ..field import BALL_RADIUS, WAYPOINT_DT
from ..geometry import integrate, wrap
from ..types import Pose2D, Trajectory
from .finish import depth_and_along
from .push_model import CONTACT
from .recovery import orbit_poses

MEMORY = 0.6  # seconds a point is kept, so an obstacle that turns into one of the LiDAR's blind spots (the tag bridge's legs block about a quarter of the beams) is not forgotten at once; longer smears it with the tag's noise
EXTRA = 0.04  # meters of clearance beyond the navigator's stop distance, so a plan the planner passes is not stopped by the navigator a moment later
ESCAPE = 0.005  # meters: a robot already inside the stop distance may still move, as long as it gets no closer than this to what it sees
STEP = 0.05  # seconds between the points checked along a plan, the navigator's own spacing
HORIZON = 2.0  # seconds of plan checked, as the navigator does
STAGE = CONTACT + 0.10  # meters behind the ball's center where the robot lines up before a push
LANE = 0.35  # meters a push is checked for at least: the ball's path and the robot's sweep behind it
LONG = 0.8  # meters a push is checked for first, so the robot aims past an obstacle from far off instead of creeping up beside it
MOUTH = (0.0, -0.4, 0.4, -0.7, 0.7)  # aim points across the goal mouth, as fractions of its half-width from the center, tried first for a straight shot in
FAN = [math.radians(15 * k) for k in sorted(range(-7, 8), key=abs)]  # push directions tried, nearest the goal first, up to 105 degrees off
LANE_EXTRA = 0.015  # meters beyond the navigator's stop distance a push lane must clear: tighter than EXTRA, so a ball 16 cm from a bottle can still be pushed out sideways
AHEAD = 0.6  # meters: an obstacle within this of the ball's straight push toward the goal hands the robot to the detour (see lane_blocked)
PUSH_SPEED = 0.12  # m/s
LOOKAHEAD = 0.25  # meters ahead on the push line the robot steers for
SUBSTEPS = 5
ARCS = [(v, w) for v in (0.18, 0.12, 0.06, -0.08) for w in np.linspace(-1.5, 1.5, 13)] + [(0.0, w) for w in (-1.2, -0.6, 0.6, 1.2)]
BALL_CLEARANCE = 0.20  # meters from the robot's center to the ball's center while going around it, as in flow.CLEARANCE


def to_field(hits, robot):
    """LiDAR points in the robot's frame, (forward, left), as field coordinates."""
    hits = np.asarray(hits, float).reshape(-1, 2)
    c, s = math.cos(robot.theta), math.sin(robot.theta)
    return np.column_stack([robot.x + c * hits[:, 0] - s * hits[:, 1], robot.y + s * hits[:, 0] + c * hits[:, 1]])


class ObstacleMemory:
    """Field-frame LiDAR points from the last MEMORY seconds, with the walls and the goal frame taken out the way the navigator takes them out."""

    def __init__(self):
        self.points = np.empty((0, 2))
        self.stamps = np.empty(0)

    def add(self, hits, robot, stamp, goal, limits):
        hits = np.asarray(hits, float).reshape(-1, 2)
        hits = inside_walls(outside_goal(hits, robot, goal, limits.goal_scan_margin), robot, limits)
        keep = self.stamps > stamp - MEMORY
        self.points = np.vstack([self.points[keep], to_field(hits, robot)])
        self.stamps = np.concatenate([self.stamps[keep], np.full(len(hits), float(stamp))])

    def current(self, now):
        return self.points[(self.stamps > now - MEMORY) & (self.stamps <= now + 0.5)]


def stop_distance(limits):
    return limits.robot_radius + limits.margin + EXTRA


def path(plan):
    """The robot's center along the first HORIZON seconds of `plan`, every STEP seconds, starting where it is now."""
    return np.array([[p.x, p.y] for p in (sample_trajectory(plan, t)[0] for t in np.arange(0.0, HORIZON + 1e-3, STEP))])


def nearest(points, xy):
    """Distance from each of the centers `xy` to the nearest of `points`."""
    if len(points) == 0:
        return np.full(len(xy), math.inf)
    return np.min(np.linalg.norm(xy[:, None, :] - points[None, :, :], axis=2), axis=1)


def blocked(plan, points, limits):
    """True if the navigator would stop `plan` for one of `points`: it comes within the stop distance, or, for a robot already that close, gets any closer."""
    if len(points) == 0:
        return False
    gaps = nearest(points, path(plan))
    return bool(np.any(gaps[1:] <= min(stop_distance(limits), gaps[0] - ESCAPE)))


def ball_in_play(point, goal, limits):
    """True if a ball centered at `point` is on the field or in the goal."""
    depth, along = depth_and_along(point, goal)
    half_goal = np.linalg.norm(np.subtract(goal[1], goal[0])) / 2
    if depth > -BALL_RADIUS and abs(along) < half_goal - BALL_RADIUS:
        return True
    return abs(point[0]) <= limits.field_width / 2 - BALL_RADIUS and abs(point[1]) <= limits.field_height / 2 - BALL_RADIUS


def segment_gap(points, a, b):
    """Distance from the segment a-b to the nearest of `points`."""
    if len(points) == 0:
        return math.inf
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip((points - a) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0)
    return float(np.min(np.linalg.norm(points - (a + t[:, None] * ab), axis=1)))


def lane_clear(ball, angle, points, limits, length=LANE):
    """True if the ball can be pushed `length` meters along `angle` with the robot, from lining up behind it to the end of the push, and the ball itself clear of `points`."""
    ball = np.asarray(ball, float)
    d = np.array([math.cos(angle), math.sin(angle)])
    if segment_gap(points, ball - STAGE * d, ball + (length - CONTACT) * d) <= limits.robot_radius + limits.margin + LANE_EXTRA:
        return False
    return segment_gap(points, ball, ball + length * d) > BALL_RADIUS + 0.02


def goal_angle(ball, goal):
    aim = np.mean(np.asarray(goal, float), axis=0)
    return math.atan2(aim[1] - ball[1], aim[0] - ball[0])


def lane_blocked(ball, goal, points, limits):
    """True if something stands within AHEAD of every straight push from the ball into the goal mouth, where the flow model, which never saw an obstacle in training, would run into it.

    While a straight line to some part of the mouth is open the flow model keeps driving, and its plans that would run into the obstacle are dropped. In the sim this scored 24 of 36 bottle episodes, against 21 when the robot was handed over whenever the line to the goal's center was blocked.
    """
    if len(points) == 0:
        return False
    ball = np.asarray(ball, float)
    posts = np.asarray(goal, float)
    center, across_mouth = posts.mean(axis=0), (posts[1] - posts[0]) / 2
    for fraction in MOUTH:
        aim = center + fraction * across_mouth
        angle = math.atan2(aim[1] - ball[1], aim[0] - ball[0])
        if lane_clear(ball, angle, points, limits, length=min(AHEAD, float(np.linalg.norm(aim - ball)))):
            return False
    return True


def room(ball, angle, goal, limits, longest=LONG):
    """How far, up to `longest`, the ball can roll along `angle` and stay in play, in 5 cm steps."""
    d = np.array([math.cos(angle), math.sin(angle)])
    length = 0.0
    while length + 0.05 <= longest + 1e-9 and ball_in_play(ball + (length + 0.05) * d, goal, limits):
        length += 0.05
    return length


def push_angle(ball, goal, points, limits):
    """The direction to push the ball past the obstacles in `points`, or None if there is none.

    In order: a straight shot at the goal, at its center or across the mouth, clear all the way in; then the fan around the goal's direction, nearest it first,
    clear for LONG meters (or to the edge of the field), then for LANE; then the two directions square to the line from the nearest obstacle point to the ball,
    since a ball pinned against a bottle can only be rolled out sideways. A push counts as clear when the robot, from lining up behind the ball to the end of
    the push, and the ball itself stay clear of `points`.
    """
    ball = np.asarray(ball, float)
    posts = np.asarray(goal, float)
    center, across_mouth = posts.mean(axis=0), (posts[1] - posts[0]) / 2

    def stage_ok(angle):
        return limits.contains(Pose2D(*(ball - STAGE * np.array([math.cos(angle), math.sin(angle)])), angle), goal)

    for fraction in MOUTH:
        aim = center + fraction * across_mouth
        angle = math.atan2(aim[1] - ball[1], aim[0] - ball[0])
        if stage_ok(angle) and lane_clear(ball, angle, points, limits, length=float(np.linalg.norm(aim - ball))):
            return angle
    base = goal_angle(ball, goal)
    for far in (True, False):
        for offset in FAN:
            angle = base + offset
            length = room(ball, angle, goal, limits)
            if length < LANE:
                continue  # the ball would leave the field
            if stage_ok(angle) and lane_clear(ball, angle, points, limits, length=length if far else LANE):
                return angle
    if len(points):
        nearest_point = points[np.argmin(np.linalg.norm(points - ball, axis=1))]
        out = math.atan2(ball[1] - nearest_point[1], ball[0] - nearest_point[0])
        for angle in sorted((out + math.pi / 2, out - math.pi / 2), key=lambda a: abs(wrap(a - base))):
            if stage_ok(angle) and room(ball, angle, goal, limits, LANE) >= LANE and lane_clear(ball, angle, points, limits):
                return angle
    return None


def push_poses(robot, ball, angle, dt=WAYPOINT_DT):
    """Eight poses that push the ball along `angle`, steering for a point LOOKAHEAD ahead on the line through the ball."""
    d = np.array([math.cos(angle), math.sin(angle)])
    ball = np.asarray(ball, float)
    pose, poses = robot, []
    for _ in range(8):
        for _ in range(SUBSTEPS):
            along = (np.array([pose.x, pose.y]) - ball) @ d
            target = ball + (along + LOOKAHEAD) * d
            error = wrap(math.atan2(target[1] - pose.y, target[0] - pose.x) - pose.theta)
            pose = integrate(pose, PUSH_SPEED, max(-0.8, min(0.8, 2.0 * error)), dt / SUBSTEPS)
        poses.append((pose.x, pose.y, pose.theta))
    return np.array(poses)


SQUARE = math.radians(30)  # heading error at which a robot in place behind the ball turns to face along the push before driving; loose enough that tag noise (about 3 degrees) cannot keep it turning


def in_place(robot, ball, angle):
    """True if the robot stands behind the ball along `angle`, near the push line, whatever way it faces."""
    d = np.array([math.cos(angle), math.sin(angle)])
    offset = np.array([robot.x, robot.y]) - np.asarray(ball, float)
    behind, lateral = -(offset @ d), abs(offset @ np.array([-d[1], d[0]]))
    return CONTACT - 0.03 <= behind <= STAGE + 0.15 and lateral < 0.06


def turn_poses(robot, angle, dt=WAYPOINT_DT):
    """Eight poses turning in place to face `angle`."""
    pose, poses = robot, []
    for _ in range(8):
        for _ in range(SUBSTEPS):
            pose = integrate(pose, 0.0, max(-1.2, min(1.2, 2.5 * wrap(angle - pose.theta))), dt / SUBSTEPS)
        poses.append((pose.x, pose.y, pose.theta))
    return np.array(poses)


def arc_poses(robot, v, w, dt=WAYPOINT_DT):
    return np.array([(p.x, p.y, p.theta) for p in (integrate(robot, v, w, k * dt) for k in range(1, 9))])


class Detour:
    """Plans around the obstacles the LiDAR sees: push the ball along the clear direction nearest the goal when lined up for it, otherwise loop around the ball to the spot behind it.

    It keeps its push direction while that stays clear, and its way around while looping, so tag noise does not swap them every replan.
    """

    def __init__(self):
        self.angle = None
        self.direction = None

    def plan(self, state, points, limits, check):
        """`check(plan)` is the planner's own safety check, returning a rejection that is empty when the plan passes. Returns a plan, or None if nothing passes."""
        ball = np.asarray(state.ball, float)
        angle = push_angle(ball, state.goal, points, limits)
        if angle is None:
            self.angle = self.direction = None
            return None
        if self.angle is not None and abs(wrap(angle - self.angle)) > 1e-6:
            d = np.array([math.cos(self.angle), math.sin(self.angle)])
            still_good = lane_clear(ball, self.angle, points, limits) and ball_in_play(ball + LANE * d, state.goal, limits)
            closer = abs(wrap(self.angle - goal_angle(ball, state.goal))) - abs(wrap(angle - goal_angle(ball, state.goal)))
            if still_good and closer < math.radians(20):
                angle = self.angle  # keep the direction it is lining up for unless the new one is clearly better
        if self.angle is None or abs(wrap(angle - self.angle)) > 1e-6:
            self.direction = None
        self.angle = angle

        def make(poses, name):
            plan = Trajectory(state.stamp, state.robot, tuple(Pose2D(*p) for p in poses), planner=name, frame=state.frame)
            return plan if not check(plan) and not blocked(plan, points, limits) else None

        if in_place(state.robot, ball, angle):
            square = abs(wrap(state.robot.theta - angle)) < SQUARE
            plan = make(push_poses(state.robot, ball, angle), "detour:push") if square else make(turn_poses(state.robot, angle), "detour:turn")
            if plan is not None:
                return plan
        ball_gap = math.hypot(state.robot.x - ball[0], state.robot.y - ball[1])

        def touches(poses):
            xy = path(Trajectory(state.stamp, state.robot, tuple(Pose2D(*p) for p in poses)))
            return np.min(np.linalg.norm(xy - ball, axis=1)) < min(BALL_CLEARANCE - 0.02, ball_gap - ESCAPE)

        # loop around the ball to the spot behind it for this push, the shorter way unless something is in the way
        behind = angle + math.pi
        here = math.atan2(state.robot.y - ball[1], state.robot.x - ball[0])
        shorter = 1.0 if math.remainder(behind - here, math.tau) > 0 else -1.0
        first = self.direction or shorter
        for direction in (first, -first):
            poses = orbit_poses(state.robot, ball, behind, direction)
            if touches(poses):
                continue
            plan = make(poses, "detour")
            if plan is not None:
                self.direction = direction
                return plan
        # both ways blocked: the arc that ends nearest the spot behind the ball
        stage = ball - STAGE * np.array([math.cos(angle), math.sin(angle)])
        best, best_cost = None, math.inf
        for v, w in ARCS:
            poses = arc_poses(state.robot, v, w)
            cost = math.hypot(poses[-1][0] - stage[0], poses[-1][1] - stage[1]) + 0.1 * abs(wrap(poses[-1][2] - angle))
            if cost >= best_cost or touches(poses):
                continue
            plan = make(poses, "detour:arc")
            if plan is not None:
                best, best_cost = plan, cost
        return best
