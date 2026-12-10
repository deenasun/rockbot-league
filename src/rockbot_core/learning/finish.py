"""Finish a goal: once the robot has the ball near the mouth, push it in along a slow arc until the whole ball is FINISH_MARGIN past the line, then stop. With the ball at the line and no clean push in, the planner backs straight off instead of turning (see at_line).

The sim's expert aimed exactly where the whole ball has crossed (the line plus one ball radius) and braked the moment it got there, so flow-v1 learned to stop at the edge.
On Lemon a centimeter of estimate error then reads as a ball on the line. This rule takes the last stretch away from the model and drives a margin past the edge.
"""

import math

import numpy as np

from ..field import BALL_RADIUS, WAYPOINT_DT
from ..geometry import integrate, wrap
from .push_model import CONTACT, SLIP_BEARING, SUBSTEPS, push
FINISH_MARGIN = 0.03  # the ball's back edge ends this far past the goal line; more would press the ball into the 15 cm deep net
FINISH_DEPTH = BALL_RADIUS + FINISH_MARGIN  # ball center depth past the line that counts as finished
STOP_DEPTH = FINISH_DEPTH + 0.01  # where the push stops, a centimeter past finished so estimate jitter does not restart it
FINISH_RANGE = 0.20  # the rule can take over once the ball center is this close to the line; 2 s at FINISH_SPEED is 24 cm
FINISH_SPEED = 0.12  # m/s, slow enough that the ball stays on the guide
MAX_TURN_RATE = 1.2  # rad/s, the sharpest arc tried for a ball outside the V
CARRIED_TURN_RATE = 0.6  # rad/s, the sharpest arc tried for a ball in the V; a turn drags the ball sideways
V_CAPTURE = math.radians(30)  # a ball this close to the nose sits in the V guide (wings splayed 35 degrees) and moves with the robot
PUSH_BEARING = math.radians(40)  # the rule only counts on pushing a ball this close to the nose; past 45 degrees a ball slid off the paper guide on Lemon
POST_INSET = BALL_RADIUS + 0.03  # aim at least this far inside each post


def mouth(goal):
    """Return the goal's center, a unit vector along its line, a unit vector into the goal and its width."""
    posts = np.asarray(goal, float)
    center = posts.mean(axis=0)
    tangent = posts[1] - posts[0]
    width = float(np.linalg.norm(tangent))
    tangent = tangent / width
    normal = np.array([tangent[1], -tangent[0]])
    if np.dot(normal, -center) > 0:
        normal = -normal  # point from the field center into the goal
    return center, tangent, normal, width


def depth_and_along(point, goal):
    """How far a point is past the goal line, and how far it is from the goal's center along the line."""
    center, tangent, normal, _ = mouth(goal)
    offset = np.asarray(point, float) - center
    return float(offset @ normal), float(offset @ tangent)


def finished(ball, goal):
    """Return True if the ball center is FINISH_DEPTH past the line, between the posts."""
    depth, along = depth_and_along(ball, goal)
    return depth >= FINISH_DEPTH and abs(along) <= mouth(goal)[3] / 2


def aim_point(ball, goal):
    """The point the ball would ideally end at: FINISH_DEPTH plus 2 cm past the line, level with the ball but kept inside the posts."""
    center, tangent, normal, width = mouth(goal)
    _, along = depth_and_along(ball, goal)
    along = float(np.clip(along, -width / 2 + POST_INSET, width / 2 - POST_INSET))
    return center + tangent * along + normal * (FINISH_DEPTH + 0.02)


def finish_poses(robot, ball, goal, dt=WAYPOINT_DT):
    """Return eight poses that finish the goal, or None if no slow arc is predicted to.

    Each candidate drives at FINISH_SPEED along one constant arc. Only a ball sitting in the V guide (within V_CAPTURE of the nose) is pushed: it rides at the nose wherever the robot goes, so the arcs are gentle,
    because with the V on any turn carries the ball sideways. Pushing a ball further off the nose would slap it with the outside of a wing.
    An arc that would carry the ball outside the posts once it reaches the goal line is thrown out, because that is the swipe that took balls back out of the goal on Lemon (Dec 7).
    The robot stops where the ball reaches STOP_DEPTH, with the last step cut short, and the remaining waypoints repeat that pose. Of the arcs that leave the ball finished, the one ending it closest to the aim point wins.
    """
    ball = np.asarray(ball, float)
    depth, along = depth_and_along(ball, goal)
    if not (-FINISH_RANGE <= depth < FINISH_DEPTH) or abs(along) > mouth(goal)[3] / 2:
        return None  # too far from the mouth, outside the posts, or already finished
    if not against_front(robot, ball):
        return None
    offset = ball - (robot.x, robot.y)
    if abs(wrap(math.atan2(offset[1], offset[0]) - robot.theta)) > V_CAPTURE:
        return None  # the ball sits outside the V, where pushing it is a slap (Dec 9), so the flow model lines up again first
    best, best_cost = None, math.inf
    for w in np.linspace(-CARRIED_TURN_RATE, CARRIED_TURN_RATE, 9):
        poses, end = _arc(robot, ball, goal, float(w), dt, True)
        if end is None or not finished(end, goal):
            continue
        cost = float(np.linalg.norm(end - aim_point(end, goal)))
        if cost < best_cost:
            best, best_cost = poses, cost
    return best


def against_front(robot, ball):
    """Return True if the ball touches the robot's front, within SLIP_BEARING of the nose."""
    offset = np.asarray(ball, float) - (robot.x, robot.y)
    bearing = wrap(math.atan2(offset[1], offset[0]) - robot.theta)
    return np.linalg.norm(offset) <= CONTACT + 0.04 and abs(bearing) <= SLIP_BEARING


def at_line(robot, ball, goal):
    """Return True if the ball is against the robot's front and has reached the goal line between the posts.

    From here, a turn would drag the ball along the line with the V guide, so the robot either finishes the push or backs straight out.
    """
    depth, along = depth_and_along(ball, goal)
    return depth >= -BALL_RADIUS and abs(along) <= mouth(goal)[3] / 2 and against_front(robot, ball)


def _toward(robot, ball):
    offset = np.asarray(ball, float) - (robot.x, robot.y)
    return offset / max(float(np.linalg.norm(offset)), 1e-9)


def _arc(robot, ball, goal, w, dt, carried=False):
    """Drive one arc, pushing the ball, until it reaches STOP_DEPTH.

    With `carried`, the ball rides at the robot's nose, as in the V guide. Returns the poses and the ball's end, or None for the ball if it never reached STOP_DEPTH (for example because it slid off)
    or would have crossed the line outside the posts.
    """
    pose, poses, stopped = robot, [], False
    lane = mouth(goal)[3] / 2 - BALL_RADIUS  # how far from the goal's center the ball's center may be as it crosses the line
    # nudge the ball onto the contact circle so a ball estimated a hair short of it still counts as touching
    reach = CONTACT - 1e-3
    ball = np.array([robot.x, robot.y]) + _toward(robot, ball) * reach
    for _ in range(8):
        for _ in range(SUBSTEPS if not stopped else 0):
            nxt = integrate(pose, FINISH_SPEED, w, dt / SUBSTEPS)
            if carried:
                pushed = carry(nxt, (reach, 0.0))
            else:
                off = ball - (nxt.x, nxt.y)
                if abs(wrap(math.atan2(off[1], off[0]) - nxt.theta)) > PUSH_BEARING:
                    pushed = ball  # too far off the nose to push; the robot slides past it
                else:
                    pushed, _ = push(nxt, ball)
            (before, _), (after, side) = depth_and_along(ball, goal), depth_and_along(pushed, goal)
            if after >= -BALL_RADIUS and abs(side) > lane:
                return poses, None  # the ball would hit a post or be dragged out along the line
            if after >= STOP_DEPTH:
                # cut this substep short so the ball stops at STOP_DEPTH instead of running into the net
                fraction = (STOP_DEPTH - before) / max(after - before, 1e-9)
                pose = integrate(pose, FINISH_SPEED * fraction, w * fraction, dt / SUBSTEPS)
                ball, stopped = ball + (pushed - ball) * fraction, True
                break
            pose, ball = nxt, pushed
        poses.append((pose.x, pose.y, pose.theta))
    return np.array(poses), (ball if stopped else None)


def carry(pose, held):
    """Where a ball held at `held` in the robot's frame sits in the field when the robot is at `pose`."""
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    return np.array([pose.x + c * held[0] - s * held[1], pose.y + s * held[0] + c * held[1]])


def should_finish(robot, ball, goal):
    """Return True if the ball is near the mouth, not yet FINISH_DEPTH in, and a slow arc is predicted to finish it."""
    return finish_poses(robot, ball, goal) is not None


def goal_side(robot, ball, goal):
    """How far the robot is past the ball toward the goal, in meters: negative when it is behind the ball, where a push goes toward the goal.

    Measured along the line from the ball to a point 10 cm inside the goal mouth, the same aim the geometric planner uses.
    """
    center, _, normal, _ = mouth(goal)
    aim = center + normal * (BALL_RADIUS + 0.1)
    toward = aim - np.asarray(ball, float)
    toward = toward / max(float(np.linalg.norm(toward)), 1e-9)
    return float(np.dot(np.array([robot.x, robot.y]) - ball, toward))


LEAVE_ZONE = 0.30  # a robot center this close to the goal line, or past it, is parked at the goal
LEAVE_BALL_DISTANCE = 0.35  # the ball must be at least this far from the robot for it to back out
LEAVE_FACING = math.radians(60)  # the robot must face within this of straight into the goal, so backing up takes it out


def should_leave_goal(robot, ball, goal):
    """Return True if the robot is parked at the goal and the ball is back out on the field behind it.

    After a goal the robot sits at the mouth with its outline inside the safety margin around the posts, and every plan that turns it around reaches further in, so all of them
    were rejected on Lemon (Dec 9) when the ball was put back on the field. Backing straight out only moves the outline out of the margin, which the safety check allows.

    A robot facing the field is not parked: backing up would take it into the goal, and on Lemon (Dec 9, IMG_1129) it sat at the mouth for 20 s doing that, stopped by the
    safety checks each time. The flow model drives it out forward.
    """
    robot_depth, robot_along = depth_and_along((robot.x, robot.y), goal)
    ball_depth, _ = depth_and_along(ball, goal)
    near = robot_depth > -LEAVE_ZONE and abs(robot_along) < mouth(goal)[3] / 2 + 0.2
    far = math.hypot(ball[0] - robot.x, ball[1] - robot.y) > LEAVE_BALL_DISTANCE  # a ball close behind would be hit by backing up
    normal = mouth(goal)[2]
    facing_in = math.cos(robot.theta) * normal[0] + math.sin(robot.theta) * normal[1] > math.cos(LEAVE_FACING)
    return near and far and facing_in and ball_depth < robot_depth - 0.05


def hold_poses(robot):
    """Eight poses that keep the robot where it is."""
    return np.array([(robot.x, robot.y, robot.theta)] * 8)
