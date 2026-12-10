"""Back away when the robot presses a ball against a goal post and neither moves.

The first version fired on any still ball against the robot's front, and on Lemon (Dec 6, IMG_1023) it backed away from a ball in the middle of the field every time the robot paused to line up behind it. So it now needs the ball beside a post and the robot itself not moving.

From a pinned spot no plan moves the ball, so the robot would press into the post for as long as it runs. Backing up gives the planner a fresh approach from where it can line the ball up with the mouth.
"""

import math

import numpy as np

from ..field import BALL_RADIUS, ROBOT_RADIUS, WAYPOINT_DT
from ..geometry import integrate, wrap
from ..types import Pose2D

SUBSTEPS = 5  # steps worked out between two waypoints

CONTACT = ROBOT_RADIUS + BALL_RADIUS
STUCK_SECONDS = 3.0  # how long the ball must stay put against the robot's front before backing off
STUCK_DISTANCE = 0.02  # the ball moving less than this in STUCK_SECONDS counts as staying put
BACK_SPEED = 0.1  # m/s while backing off
BACK_SECONDS = 2.0  # backing off for this long moves the robot about 20 cm
NEAR_POST = 0.15  # only a ball this close to a goal post can be pinned; anywhere else a still ball means the robot is lining up
ROBOT_STILL = 0.03  # the robot moving less than this in STUCK_SECONDS means it is pressing, not manoeuvring


def touching(robot, ball):
    """Return True if the ball is against the robot's front."""
    dx, dy = ball[0] - robot.x, ball[1] - robot.y
    bearing = wrap(math.atan2(dy, dx) - robot.theta)
    return math.hypot(dx, dy) <= CONTACT + 0.04 and abs(bearing) <= math.radians(60)


def near_post(ball, goal):
    return min(np.linalg.norm(np.asarray(ball, float) - post) for post in np.asarray(goal, float)) <= NEAR_POST


def in_goal(ball, goal):
    """Return True if the ball is past the goal line between the posts, which is a goal, not a pinned ball."""
    posts = np.asarray(goal, float)
    center = posts.mean(axis=0)
    tangent = posts[1] - posts[0]
    width = float(np.linalg.norm(tangent))
    tangent /= width
    normal = np.array([tangent[1], -tangent[0]])
    if np.dot(normal, -center) > 0:
        normal = -normal  # point from the field center into the goal
    offset = np.asarray(ball, float) - center
    return np.dot(offset, normal) > 0 and abs(np.dot(offset, tangent)) <= width / 2


def back_off_poses(robot, dt=WAYPOINT_DT):
    """Eight poses straight back from the robot at BACK_SPEED, keeping its heading."""
    c, s = math.cos(robot.theta), math.sin(robot.theta)
    return np.array(
        [[robot.x - c * BACK_SPEED * dt * k, robot.y - s * BACK_SPEED * dt * k, robot.theta] for k in range(1, 9)]
    )


MISS_REACH = 0.35  # a ball this close beside the robot was just missed
MISS_BEARING = (math.radians(35), math.radians(110))  # beside the robot: past the V's mouth, not behind it
REALIGN_SPEED = 0.1  # m/s backwards while realigning
REALIGN_SECONDS = 2.0


def missed(robot, ball):
    """Return True if the ball sits close beside the robot, where the flow model would circle it (it learned from an expert that never reverses)."""
    dx, dy = ball[0] - robot.x, ball[1] - robot.y
    bearing = abs(wrap(math.atan2(dy, dx) - robot.theta))
    return math.hypot(dx, dy) < MISS_REACH and MISS_BEARING[0] < bearing < MISS_BEARING[1]


def realign_poses(robot, ball, dt=WAYPOINT_DT):
    """Eight poses that reverse along an arc, swinging the nose toward the ball, then stop once the ball is dead ahead: a three-point turn instead of a circle.

    Of a few turn rates, the one leaving the ball closest to straight ahead wins, provided the robot never comes within reach of the ball while reversing.
    """
    best, best_bearing = None, math.inf
    for w in np.linspace(-1.2, 1.2, 13):
        pose, poses, ok, stopped = robot, [], True, False
        for _ in range(8):
            if not stopped:
                pose = integrate(pose, -REALIGN_SPEED, float(w), dt)
                dx, dy = ball[0] - pose.x, ball[1] - pose.y
                if math.hypot(dx, dy) < CONTACT + 0.02:
                    ok = False
                    break
                stopped = abs(wrap(math.atan2(dy, dx) - pose.theta)) < math.radians(10)
            poses.append((pose.x, pose.y, pose.theta))
        if not ok:
            continue
        bearing = abs(wrap(math.atan2(ball[1] - pose.y, ball[0] - pose.x) - pose.theta))
        if bearing < best_bearing:
            best, best_bearing = np.array(poses), bearing
    return best


ORBIT_RADIUS = 0.30  # meters from the ball's center the robot circles at: clear of the V, wings and body
ORBIT_SPEED = 0.15  # m/s
ORBIT_LEAD = 0.6  # radians ahead on the circle the robot steers toward
ORBIT_TURN = 1.2  # rad/s at most, so it always drives forward instead of turning in place


def orbit_poses(robot, ball, behind_angle, direction, dt=WAYPOINT_DT):
    """Eight poses that drive around the ball at ORBIT_RADIUS, in `direction` (+1 counterclockwise), steering for a point ORBIT_LEAD ahead on the circle, until the robot reaches `behind_angle`.

    On Lemon (Dec 9, IMG_1126) the flow model, kept 20 cm from the ball until it is behind it, rarely offered a plan that went around and hovered for 30 s.
    The geometric planner's turn-then-drive approach never drove because the tag's heading wobble kept it turning in place; this one always moves forward, steering smoothly.
    """
    bx, by = ball
    pose, poses = robot, []
    for _ in range(8):
        for _ in range(SUBSTEPS):
            angle = math.atan2(pose.y - by, pose.x - bx)
            if abs(wrap(behind_angle - angle)) > 0.15:
                angle += direction * ORBIT_LEAD
            else:
                angle = behind_angle  # arrived behind the ball: head for the point straight behind it
            target = (bx + ORBIT_RADIUS * math.cos(angle), by + ORBIT_RADIUS * math.sin(angle))
            error = wrap(math.atan2(target[1] - pose.y, target[0] - pose.x) - pose.theta)
            w = max(-ORBIT_TURN, min(ORBIT_TURN, 2.5 * error))
            v = ORBIT_SPEED if abs(error) < 1.0 else ORBIT_SPEED / 3  # slow down for a sharp turn, but keep moving
            pose = integrate(pose, v, w, dt / SUBSTEPS)
        poses.append((pose.x, pose.y, pose.theta))
    return np.array(poses)


class StuckRecovery:
    def __init__(self):
        self.reset()

    def reset(self):
        self.history = []  # (stamp, ball, robot position) while the ball is pinned-looking: against the robot's front, beside a post
        self.backing_until = -math.inf

    def backing(self, stamp):
        return stamp < self.backing_until

    def update(self, state):
        """Record this state and return True if the robot should back off now."""
        stamp = state.stamp
        if self.backing(stamp):
            return True
        ball = np.asarray(state.ball, float)
        robot = np.array([state.robot.x, state.robot.y])
        if not touching(state.robot, ball) or not near_post(ball, state.goal) or in_goal(ball, state.goal):
            self.history = []
            return False
        self.history = [h for h in self.history if h[0] >= stamp - STUCK_SECONDS - 1.0] + [(stamp, ball, robot)]
        oldest_stamp, oldest_ball, oldest_robot = self.history[0]
        if stamp - oldest_stamp < STUCK_SECONDS:
            return False
        ball_moved = max(np.linalg.norm(b - oldest_ball) for _, b, _ in self.history)
        robot_moved = max(np.linalg.norm(r - oldest_robot) for _, _, r in self.history)
        if ball_moved >= STUCK_DISTANCE or robot_moved >= ROBOT_STILL:
            # something moved: keep only the last STUCK_SECONDS so an old push does not hide a new pin
            self.history = [h for h in self.history if h[0] >= stamp - STUCK_SECONDS]
            return False
        self.history = []
        self.backing_until = stamp + BACK_SECONDS
        return True
