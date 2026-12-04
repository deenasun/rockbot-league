"""Scripted expert. It drives behind the ball, turns to face the aim point and pushes the ball in, replanning from the
current state every PLAN_DT. It records the demonstrations and doubles as the Lab 4 style last-resort planner.

Each call builds a path (the robot, around the ball when the ball is in the way, a point behind the ball on the line
from the aim point, the ball, and on past it), then drives a unicycle along it with pure pursuit for
CHUNK_SIZE * WAYPOINT_DT seconds and returns its pose every WAYPOINT_DT.
"""

import numpy as np

from rockbot_core.field import (
    BALL_RADIUS,
    CHUNK_SIZE,
    CONTROL_DT,
    FIELD_LENGTH,
    FIELD_WIDTH,
    GOAL_WIDTH,
    MAX_LINEAR,
    ROBOT_RADIUS,
    WAYPOINT_DT,
    WHEEL_SEPARATION,
    goal_scored,
    wrap_angle,
)
from rockbot_core.motion.diff_drive import unicycle_step
from rockbot_core.motion.feasibility import (
    DEFENDER_CLEARANCE,
    PLAN_MARGIN,
    depths,
    wall_depth,
    wall_distance,
)
from rockbot_core.planners.interface import Planner

AIM_X = FIELD_LENGTH / 2 + 0.05
AIM_LIMIT = GOAL_WIDTH / 2 - BALL_RADIUS - 0.04
CONTACT = ROBOT_RADIUS + BALL_RADIUS
AVOID_RADIUS = CONTACT + 0.04
ARC_RADIUS = CONTACT + 0.12
SIDE_BAND = 0.12
LINE_CLEARANCE = 2 * ROBOT_RADIUS + 0.07
DETOUR_RADIUS = DEFENDER_CLEARANCE + 0.04
PUSH_REACH = 0.15
INSIDE_X = FIELD_LENGTH / 2 - ROBOT_RADIUS - PLAN_MARGIN - 0.01
INSIDE_Y = FIELD_WIDTH / 2 - ROBOT_RADIUS - PLAN_MARGIN - 0.01

FAR = 1.0
ARC_STEP = np.deg2rad(35)
ARC_END = np.deg2rad(160)
PUSH_LOOKAHEAD = 0.30
PUSH_TURN_RATE = 0.25
PUSH_HEADING = np.deg2rad(25)
DRIBBLE_LIMIT = np.deg2rad(60)
HEADING_GAIN = 2.5
TURN_IN_PLACE = np.deg2rad(70)
REVERSE_BEARING = np.deg2rad(115)
REVERSE_DISTANCE = 0.45
REVERSE_SPEED = 0.10
ACCELERATION = 0.5
ANGULAR_ACCELERATION = 6.0
STEPS_PER_WAYPOINT = round(WAYPOINT_DT / CONTROL_DT)
TURNS = [0] + [sign * 5 * step for step in range(1, 19) for sign in (1, -1)]
EDGE = 1e-6


def unit(vector):
    return vector / max(np.hypot(vector[0], vector[1]), 1e-9)


def other(side):
    return "right" if side == "left" else "left"


def closest_on_segment(start, end, point):
    step = end - start
    length_squared = step[0] ** 2 + step[1] ** 2
    if length_squared < 1e-12:
        return start.copy(), 0.0
    fraction = np.clip((point - start) @ step / length_squared, 0.0, 1.0)
    return start + fraction * step, fraction


def segment_distance(start, end, point):
    closest, _ = closest_on_segment(start, end, point)
    return np.hypot(closest[0] - point[0], closest[1] - point[1])


def clamp_inside(point):
    return np.array(
        [np.clip(point[0], -INSIDE_X, INSIDE_X), np.clip(point[1], -INSIDE_Y, INSIDE_Y)]
    )


def wall_normal(point):
    """Unit vector pointing away from the nearest wall."""
    step = 1e-3
    gradient = np.array(
        [
            wall_distance(point + [step, 0.0]) - wall_distance(point - [step, 0.0]),
            wall_distance(point + [0.0, step]) - wall_distance(point - [0.0, step]),
        ]
    )
    return unit(gradient)


def line_clear(start, end):
    """No point between start and end sits deeper in a wall band than start does."""
    limit = wall_depth(start) + 1e-6
    count = max(int(np.ceil(np.hypot(end[0] - start[0], end[1] - start[1]) / 0.02)), 1)
    for index in range(1, count + 1):
        if wall_depth(start + (end - start) * index / count) > limit:
            return False
    return True


def clears(ball, aim, defender):
    """The robot pushing the ball toward aim stays LINE_CLEARANCE from the defender, or the defender is behind it."""
    direction = unit(aim - ball)
    start = ball - CONTACT * direction
    if (defender - start) @ direction < 0:
        return True
    return segment_distance(start, aim, defender) >= LINE_CLEARANCE


def point_at(path, lengths, distance):
    distance = min(max(distance, 0.0), lengths[-1])
    index = min(int(np.searchsorted(lengths, distance, side="right")) - 1, len(path) - 2)
    span = lengths[index + 1] - lengths[index]
    fraction = 0.0 if span < 1e-12 else (distance - lengths[index]) / span
    return path[index] + fraction * (path[index + 1] - path[index])


def progress_along(path, lengths, point, progress, window):
    """Arc length of the closest point on the path, searched only between progress and progress + window."""
    best, best_distance = progress, np.inf
    for index in range(len(path) - 1):
        if lengths[index + 1] < progress or lengths[index] > progress + window:
            continue
        _, fraction = closest_on_segment(path[index], path[index + 1], point)
        along = lengths[index] + fraction * (lengths[index + 1] - lengths[index])
        along = min(max(along, progress), progress + window)
        closest = point_at(path, lengths, along)
        distance = np.hypot(closest[0] - point[0], closest[1] - point[1])
        if distance < best_distance:
            best, best_distance = along, distance
    return best


def detour(points, center, radius):
    """Inserts a point, pushed out to just past radius, wherever a segment cuts within radius of center, the way the
    Lab 8 planner pushed its waypoints off the cones."""
    points = [np.asarray(point, dtype=np.float64) for point in points]
    index = 0
    while index < len(points) - 1 and len(points) < 12:
        start, end = points[index], points[index + 1]
        if np.hypot(*(start - center)) < radius:
            index += 1
            continue
        closest, _ = closest_on_segment(start, end, center)
        offset = closest - center
        if np.hypot(*offset) >= radius:
            index += 1
            continue
        if np.hypot(*offset) < 1e-6:
            step = unit(end - start)
            offset = np.array([-step[1], step[0]])
        points.insert(index + 1, clamp_inside(center + (radius + 0.02) * unit(offset)))
    return points


def steer(bearing, speed, turn_rate, reverse=False):
    """Turn toward a point at the given bearing. Forward speed falls off as the bearing grows and is zero past
    TURN_IN_PLACE, so a robot facing away turns in place first. With reverse, a point well behind is backed up to."""
    if reverse and abs(bearing) > REVERSE_BEARING:
        rear = wrap_angle(bearing - np.pi)
        angular = np.clip(HEADING_GAIN * rear, -turn_rate, turn_rate)
        linear = (
            -REVERSE_SPEED
            * max(0.0, np.cos(rear) - np.cos(TURN_IN_PLACE))
            / (1 - np.cos(TURN_IN_PLACE))
        )
        return linear, angular
    angular = np.clip(HEADING_GAIN * bearing, -turn_rate, turn_rate)
    linear = speed * max(0.0, np.cos(bearing) - np.cos(TURN_IN_PLACE)) / (1 - np.cos(TURN_IN_PLACE))
    return linear, angular


def limit(desired_linear, desired_angular, linear, angular):
    """Acceleration limits from the last command, then the Burger's wheel limit, so the tracker can follow."""
    linear = np.clip(
        desired_linear, linear - ACCELERATION * CONTROL_DT, linear + ACCELERATION * CONTROL_DT
    )
    angular = np.clip(
        desired_angular,
        angular - ANGULAR_ACCELERATION * CONTROL_DT,
        angular + ANGULAR_ACCELERATION * CONTROL_DT,
    )
    wheel_limit = 0.95 * (MAX_LINEAR - abs(angular) * WHEEL_SEPARATION / 2)
    return np.clip(linear, -wheel_limit, wheel_limit), angular


class ScriptedPlanner(Planner):
    name = "scripted"

    def __init__(self, seed=None):
        self.reset(seed)

    def reset(self, seed=None):
        self.rng = np.random.default_rng(None if seed is None else [seed, 1])
        self.cruise = self.rng.uniform(0.15, 0.20)
        self.push_speed = self.rng.uniform(0.10, 0.14)
        self.approach = self.rng.uniform(0.22, 0.30)
        self.aim_offset = self.rng.uniform(-0.05, 0.05)
        self.lookahead = self.rng.uniform(0.18, 0.24)
        self.turn_rate = self.rng.uniform(1.6, 2.2)
        self.circle_coin = "left" if self.rng.random() < 0.5 else "right"
        self.defender_coin = "left" if self.rng.random() < 0.5 else "right"
        self.side = None
        self.circle_side = None
        self.defender_side = None
        self.mode = "approach"

    def plan(self, state):
        robot = np.asarray(state.robot, dtype=np.float64)
        ball = np.asarray(state.ball, dtype=np.float64)[:2]
        defender_pose = (
            None if state.defender is None else np.asarray(state.defender, dtype=np.float64)
        )
        defender = None if defender_pose is None else defender_pose[:2]
        velocity = np.asarray(state.robot_velocity, dtype=np.float64)
        if goal_scored(ball):
            self.mode = "done"
            return self.drive(robot, velocity, None, ball, defender_pose)
        aim = self.aim_point(ball, defender)
        path = self.build_path(robot, ball, aim, defender)
        return self.drive(robot, velocity, path, ball, defender_pose)

    def aim_point(self, ball, defender):
        """A point in the goal. With the defender in the way, a point in the goal past it on the open side, or else a
        point just past where the line from the ball touches a circle around the defender."""
        aim = np.array([AIM_X, np.clip(self.aim_offset, -AIM_LIMIT, AIM_LIMIT)])
        if defender is None or clears(ball, aim, defender):
            return aim
        direction = unit(aim - ball)
        across = direction[0] * (defender[1] - ball[1]) - direction[1] * (defender[0] - ball[0])
        defender_on = "left" if across > 0 else "right"
        if self.defender_side is None or (abs(across) > 0.12 and defender_on == self.defender_side):
            side = self.defender_coin if abs(across) < 0.05 else other(defender_on)
            if wall_depth(self.past_defender(ball, defender, side)) > 0:
                side = other(side)
            self.defender_side = side
            if self.side is None:
                self.side = side
        sign = 1.0 if self.defender_side == "left" else -1.0
        for y in np.linspace(aim[1], sign * AIM_LIMIT, 5):
            candidate = np.array([AIM_X, y])
            if clears(ball, candidate, defender):
                return candidate
        return self.past_defender(ball, defender, self.defender_side)

    def past_defender(self, ball, defender, side):
        sign = 1.0 if side == "left" else -1.0
        offset = defender - ball
        distance = np.hypot(offset[0], offset[1])
        radius = LINE_CLEARANCE + 0.02
        angle = np.arctan2(offset[1], offset[0]) + sign * np.arcsin(
            min(1.0, radius / max(distance, 1e-9))
        )
        reach = np.sqrt(max(distance**2 - radius**2, 0.0)) + 0.15
        return ball + reach * np.array([np.cos(angle), np.sin(angle)])

    def build_path(self, robot, ball, aim, defender):
        position = robot[:2]
        directions = self.directions(ball, aim, defender)
        if self.in_guide(robot, ball):
            push = self.push_direction(robot, directions, defender)
            if push is not None:
                self.mode = "push"
                return np.array([position, ball, ball + FAR * push])
        direction = self.approach_line(ball, directions, defender)
        normal = np.array([-direction[1], direction[0]])
        relative = position - ball
        along = relative @ direction
        across = relative @ normal
        heading_error = wrap_angle(robot[2] - np.arctan2(direction[1], direction[0]))
        if self.in_corridor(along, across, heading_error):
            self.mode = "line"
            approach = [position, ball + 0.5 * along * direction]
        else:
            self.mode = "approach"
            behind = ball - (self.approach + 0.08) * direction
            approach = [position]
            if segment_distance(position, behind, ball) < AVOID_RADIUS:
                approach += self.around_ball(ball, direction, along, across)
            approach.append(behind)
        if defender is not None:
            approach = detour(approach, defender, DETOUR_RADIUS)
        return np.array(approach + [ball, ball + FAR * direction])

    def in_guide(self, robot, ball):
        """The ball sits in the front guide."""
        dx, dy = ball - robot[:2]
        forward = np.cos(robot[2]) * dx + np.sin(robot[2]) * dy
        lateral = -np.sin(robot[2]) * dx + np.cos(robot[2]) * dy
        return 0.0 < forward < CONTACT + 0.04 and abs(lateral) < (
            0.05 if self.mode == "push" else 0.04
        )

    def in_corridor(self, along, across, heading_error):
        """Behind the ball and close to the line from the aim point through it. Close to the ball the robot must also
        face along the line already, or it would reach the ball before it has turned."""
        if self.mode in ("line", "push"):
            return along < -0.03 and abs(across) < 0.05 + 0.35 * -along
        lined_up = along < -(CONTACT + 0.1) or abs(heading_error) < np.deg2rad(30)
        return along < -0.05 and abs(across) < 0.03 + 0.25 * -along and lined_up

    def directions(self, ball, aim, defender):
        """Directions to push the ball, best first: toward the aim point, toward the rest of the goal mouth when the aim
        is in the goal, then turned from the aim in 5 degree steps up to 90."""
        candidates = [unit(aim - ball)]
        if goal_scored(aim):
            for y in sorted(np.linspace(-AIM_LIMIT, AIM_LIMIT, 7), key=lambda y: abs(y - aim[1])):
                point = np.array([AIM_X, y])
                if defender is None or clears(ball, point, defender):
                    candidates.append(unit(point - ball))
        base = np.arctan2(candidates[0][1], candidates[0][0])
        return candidates + [
            np.array([np.cos(angle), np.sin(angle)]) for angle in base + np.deg2rad(TURNS[1:])
        ]

    def push_direction(self, robot, directions, defender):
        """With the ball in the guide: the first direction within DRIBBLE_LIMIT of the heading, turned to at most
        PUSH_HEADING from it, along which the robot can drive PUSH_REACH without going deeper into a wall band or
        near the defender."""
        position = robot[:2]
        for direction in directions:
            error = wrap_angle(np.arctan2(direction[1], direction[0]) - robot[2])
            if abs(error) >= DRIBBLE_LIMIT:
                continue
            heading = robot[2] + np.clip(error, -PUSH_HEADING, PUSH_HEADING)
            step = np.array([np.cos(heading), np.sin(heading)])
            end = position + PUSH_REACH * step
            if not line_clear(position, end):
                continue
            if (
                defender is not None
                and segment_distance(position, end, defender) < DEFENDER_CLEARANCE + 0.01
            ):
                continue
            return step
        return None

    def approach_line(self, ball, directions, defender):
        """The first direction whose line-up point behind the ball, and line from there to contact, stay out of the
        wall bands and clear of the defender."""
        distance = self.approach + 0.08
        for direction in directions:
            behind = ball - distance * direction
            contact = ball - (CONTACT - 0.03) * direction
            if wall_depth(behind) > 0.0 or not line_clear(behind, contact):
                continue
            if (
                defender is not None
                and segment_distance(behind, contact, defender) < DEFENDER_CLEARANCE + 0.02
            ):
                continue
            return direction
        return directions[0]

    def around_ball(self, ball, direction, along, across):
        """Points on a circle around the ball, from where the robot's tangent touches it to behind the ball."""
        side = self.ball_side(ball, direction, along, across)
        return [clamp_inside(point) for point in self.arc(ball, direction, along, across, side)]

    def arc(self, ball, direction, along, across, side):
        normal = np.array([-direction[1], direction[0]])
        sign = 1.0 if side == "left" else -1.0
        angle = np.arctan2(across, along)
        start = angle + sign * np.arccos(min(1.0, ARC_RADIUS / max(np.hypot(along, across), 1e-9)))
        end = sign * ARC_END
        if sign * (end - start) <= 0:
            return []
        count = max(int(np.ceil(abs(end - start) / ARC_STEP)), 1)
        points = []
        for index in range(count + 1):
            point_angle = start + (end - start) * index / count
            points.append(
                ball + ARC_RADIUS * (np.cos(point_angle) * direction + np.sin(point_angle) * normal)
            )
        return points

    def ball_side(self, ball, direction, along, across):
        """The robot's own side of the ball-aim line. Roughly on the line in front of the ball, the episode's coin
        decides once and the choice holds."""
        ambiguous = along > 0 and abs(across) < SIDE_BAND
        if ambiguous:
            if self.circle_side is None:
                self.circle_side = self.circle_coin
            side = self.circle_side
        else:
            side = "left" if across > 0 else "right"
        fits = self.arc_fits(ball, direction, along, across, side)
        if not fits and self.arc_fits(ball, direction, along, across, other(side)):
            side = other(side)
            if ambiguous:
                self.circle_side = side
        if self.side is None:
            self.side = side
        return side

    def arc_fits(self, ball, direction, along, across, side):
        return all(
            wall_depth(point) == 0.0 for point in self.arc(ball, direction, along, across, side)
        )

    def drive(self, robot, velocity, path, ball, defender):
        """Pure pursuit of a unicycle along the path from the robot's current pose and velocity. Where the next step
        would take the footprint deeper into the margins the feasibility layer checks (walls, defender) or, unless
        pushing, closer to the ball, it slides along the obstacle, and stops if even that is blocked."""
        pose = robot.copy()
        linear, angular = float(velocity[0]), float(velocity[1])
        pushing = self.mode in ("push", "line")
        lookahead = PUSH_LOOKAHEAD if self.mode == "push" else self.lookahead
        reverse = False
        if path is not None:
            steps = np.diff(path, axis=0)
            lengths = np.concatenate([[0.0], np.cumsum(np.hypot(steps[:, 0], steps[:, 1]))])
            if self.mode == "approach" and lengths[1] < REVERSE_DISTANCE:
                reverse = (
                    abs(wrap_angle(np.arctan2(steps[0, 1], steps[0, 0]) - pose[2]))
                    > REVERSE_BEARING
                )
        progress = 0.0
        waypoints = []
        for step in range(CHUNK_SIZE * STEPS_PER_WAYPOINT):
            if path is None:
                next_linear, next_angular = limit(0.0, 0.0, linear, angular)
            else:
                progress = progress_along(path, lengths, pose[:2], progress, 2 * lookahead)
                heading = point_at(path, lengths, progress + lookahead) - pose[:2]
                distance = np.hypot(*(pose[:2] - ball))
                speed = (
                    self.push_speed if pushing and distance < self.approach + 0.1 else self.cruise
                )
                turn_rate = self.turn_rate
                if self.mode == "push" or (pushing and distance < CONTACT + 0.05):
                    turn_rate = PUSH_TURN_RATE
                next_linear, next_angular = self.toward(
                    pose, heading, speed, turn_rate, linear, angular, reverse
                )
                next_pose = unicycle_step(pose, next_linear, next_angular, CONTROL_DT)
                normal = self.blocking(pose, next_pose, ball, defender, pushing)
                if normal is not None:
                    slide = unit(heading)
                    slide = slide - min(0.0, slide @ normal) * normal
                    if np.hypot(*slide) < 0.2:
                        slide = np.array([-normal[1], normal[0]])
                        if slide @ np.array([np.cos(pose[2]), np.sin(pose[2])]) < 0:
                            slide = -slide
                    next_linear, next_angular = self.toward(
                        pose, slide, speed, turn_rate, linear, angular, reverse
                    )
            next_pose = unicycle_step(pose, next_linear, next_angular, CONTROL_DT)
            if self.blocking(pose, next_pose, ball, defender, pushing) is not None:
                next_linear = 0.0
                next_pose = unicycle_step(pose, 0.0, next_angular, CONTROL_DT)
                if self.blocking(pose, next_pose, ball, defender, pushing) is not None:
                    next_angular = 0.0
                    next_pose = pose.copy()
            linear, angular = next_linear, next_angular
            pose = next_pose
            if (step + 1) % STEPS_PER_WAYPOINT == 0:
                waypoints.append(pose)
        return np.array(waypoints)

    def toward(self, pose, direction, speed, turn_rate, linear, angular, reverse=False):
        bearing = wrap_angle(np.arctan2(direction[1], direction[0]) - pose[2])
        desired_linear, desired_angular = steer(bearing, speed, turn_rate, reverse)
        return limit(desired_linear, desired_angular, linear, angular)

    def blocking(self, pose, next_pose, ball, defender, pushing):
        """Unit vector away from whatever the step from pose to next_pose would push into, or None. A step may go
        deeper by EDGE, or by a thousandth of its length, so sliding along an edge is not stopped by rounding."""
        slack = EDGE + 0.001 * np.hypot(next_pose[0] - pose[0], next_pose[1] - pose[1])
        before = depths(pose, defender)
        after = depths(next_pose, defender)
        if after[0] > before[0] + slack:
            return wall_normal(pose[:2])
        if after[1] > before[1] + slack:
            return unit(pose[:2] - defender[:2])
        if not pushing:
            offset = pose[:2] - ball
            distance = np.hypot(*(next_pose[:2] - ball))
            if distance < CONTACT + 0.01 and distance < np.hypot(*offset) - slack:
                return unit(offset)
        return None
