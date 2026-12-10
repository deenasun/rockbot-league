"""Run a trained checkpoint as a planner the navigator can use, and count how often it falls back to the geometric planner."""

import math
import time
from dataclasses import replace

import numpy as np

from ..control import validate_trajectory
from ..estimation import V_MOUTH, in_mouth
from ..planners.flow import FlowSampler
from ..planning import GeometricPlanner
from ..field import PLAN_DT, WAYPOINT_DT
from ..geometry import integrate
from ..types import Pose2D, State, Trajectory
from .features import state_to_features
from .push_model import boundary_margin, predict_ball, pushes_away, rank, segment_twist
from .dribble import dribble_poses
from .finish import at_line, finish_poses, finished, goal_side, hold_poses, should_leave_goal
from .governor import CARRY_SPEED, MAX_SPEED, carrying, retime
from .obstacles import Detour, ObstacleMemory, blocked, lane_blocked
from .recovery import BACK_SECONDS, MISS_REACH, ORBIT_RADIUS, REALIGN_SECONDS, StuckRecovery, back_off_poses, missed, orbit_poses, realign_poses


TAKE_OVER = -0.05  # meters: a robot this far behind the ball, or less, measured toward the goal, is on the wrong side and the geometric planner takes over
HAND_BACK = -0.18  # it hands back to the flow model once the robot is this far behind the ball
SIDE_STUCK_SECONDS = 8.0  # a ball beside the robot that has not moved for this long gets the realign move too (4 s fired in ordinary play in the sim; the lab standoff lasted 40 s)
SIDE_STUCK_DISTANCE = 0.04  # the ball moving less than this counts as not moving
MISS_WINDOW = 1.5  # seconds after the ball was last in the V during which a ball beside the robot counts as just missed
FRONT_FRESH = 0.3  # seconds: an older front-camera frame is not checked against the push model's expectation


BEHIND = -0.05  # meters: a robot less far behind the ball than this, measured toward the goal, is level with it or on its goal side
ORBIT_RANGE = 0.6  # meters: on the goal side of the ball and closer than this, the robot drives around it (see _orbit)
CLEARANCE = 0.20  # meters from the robot's center to the ball's center that keeps the V, its wings and the body off the ball however the robot turns


def comes_close(start, poses, ball, dt=WAYPOINT_DT, clearance=CLEARANCE):
    """Return True if the robot's center passes within `clearance` of the ball anywhere along the plan, checked between waypoints too."""
    ball = np.asarray(ball, float)
    previous = start
    for pose in poses:
        v, w = segment_twist(previous, pose, dt)
        for k in range(1, 6):
            p = integrate(previous, v, w, k * dt / 5)
            if math.hypot(ball[0] - p.x, ball[1] - p.y) < clearance:
                return True
        previous = pose
    return False


class FlowPlanner:
    def __init__(
        self,
        checkpoint,
        limits,
        steps=10,
        seed=106,
        ball_radius=0.05,
        hold_noise=False,
        candidates=1,
        recover=False,
        finish=False,
        governor=False,
        clearing=False,
        realign=False,
        approach=False,
        corner=False,
        dribble=False,
        extras=True,
        no_away=False,
    ):
        if (limits.field_width, limits.field_height) != (2.0, 1.5):
            raise ValueError("flow policy requires a centered 2.0 by 1.5 m field")
        self.sampler = FlowSampler(checkpoint, num_steps=steps, device="cpu", seed=seed, hold_noise=hold_noise)
        self.limits = limits
        self.fallback = GeometricPlanner(limits, ball_radius=ball_radius)
        self.plans = self.fallbacks = 0
        self.last_rejection = ""
        self.last_inference_seconds = 0.0
        # With several candidates, each replan samples that many plans and keeps the one a simple push model says sends the ball closest to the goal (see push_model).
        self.candidates = candidates
        self.previous_poses = None
        # Back away from a ball that stays put against the robot's front, such as one pinned on a post (see recovery).
        self.recovery = StuckRecovery() if recover else None
        # Push a held ball the last stretch into the goal and stop once all of it is a margin past the line (see finish).
        self.finish = finish
        self.guard_until = -math.inf
        self.leave_until = -math.inf
        # Walk each flow plan's path at a smooth, capped speed instead of the sampled plan's own (see governor).
        self.governor = governor
        # Nudge plans that would slap the ball with the side of the guide down the ranking (see push_model.side_contact).
        self.clearing = clearing
        # Reverse and swing the nose back to a ball the robot just missed, instead of circling it (see recovery.realign_poses).
        self.realign = realign
        self.realign_until = -math.inf
        self.last_carry = -math.inf
        self.beside_since = None
        # Check where the push model expected the ball against what the front camera sees, when it runs, and realign at once when the ball slipped out of the V (see _front_check).
        self.expected = None
        self.front_note = ""
        self.realign_reason = ""
        # Get behind the ball with the geometric planner when the robot is on the goal side of it (see _approach).
        self.approach = approach
        self.approaching = False
        # Push a ball that sits too close to a line for a straight push at an angle first (see _corner).
        self.corner = corner
        # Carry a ball held in the V toward the goal along gentle arcs (see dribble).
        self.dribble = dribble
        # False ranks and checks plans as on Dec 6: no continuity, side or boundary terms, and no out-of-bounds skip
        self.extras = extras
        # never use a plan the push model says pushes the ball away from the goal while another plan would not (see push_model.pushes_away)
        self.no_away = no_away
        self.orbit_direction = None
        self.memory = ObstacleMemory()
        self.detour = Detour()
        self.points = np.empty((0, 2))

    def see(self, hits, robot, stamp, goal):
        """Take a LiDAR scan, as points (forward, left) in the robot's frame from where it stood at `stamp`, so plans keep clear of what it shows."""
        self.memory.add(hits, robot, stamp, goal, self.limits)

    def _reject(self, plan, state):
        """The navigator's checks on `plan`, plus the one it makes against the LiDAR: a rejection, or an empty string when the plan passes."""
        rejection = validate_trajectory(plan, state, state.stamp, self.limits)
        if not rejection and blocked(plan, self.points, self.limits):
            rejection = "obstacle on planned path"
        return rejection

    def plan(self, state: State) -> Trajectory:
        if not state.valid or not state.finite():
            raise ValueError("valid finite state required")
        self.plans += 1
        self.points = self.memory.current(state.stamp)
        surprise, seen = self._front_check(state)
        if self.recovery is not None and self.recovery.update(state):
            plan = Trajectory(
                state.stamp,
                state.robot,
                tuple(Pose2D(*p) for p in back_off_poses(state.robot)),
                planner="backoff",
                frame=state.frame,
            )
            rejection = self._reject(plan, state)
            if not rejection:
                self.last_rejection = ""
                self.previous_poses = None
                return plan
            self.recovery.reset()  # backing up is blocked, so plan normally
        if self.finish:
            if state.stamp < self.guard_until:
                poses, name = back_off_poses(state.robot), "guard"
            elif state.stamp < self.leave_until or should_leave_goal(state.robot, state.ball, state.goal):
                # parked at the goal with the ball back on the field: back straight out before planning
                poses, name = back_off_poses(state.robot), "leave"
                if state.stamp >= self.leave_until:
                    self.leave_until = state.stamp + BACK_SECONDS
            elif finished(state.ball, state.goal):
                poses, name = hold_poses(state.robot), "scored"
            else:
                poses, name = finish_poses(state.robot, state.ball, state.goal), "finish"
                if poses is None and at_line(state.robot, state.ball, state.goal):
                    # no clean push in from here, and any turn would drag the ball out along the line, so back straight off and approach again
                    poses, name = back_off_poses(state.robot), "guard"
                    self.guard_until = state.stamp + BACK_SECONDS  # back off the full 20 cm, not just out of contact
            if poses is not None:
                plan = Trajectory(
                    state.stamp, state.robot, tuple(Pose2D(*p) for p in poses), planner=name, frame=state.frame
                )
                rejection = self._reject(plan, state)
                if not rejection:
                    self.last_rejection = ""
                    self.previous_poses = None
                    if name == "finish":
                        self._expect(state, poses)
                    return plan
        if self.dribble:
            poses = dribble_poses(state.robot, state.ball, state.goal)
            plan = None if poses is None else self._fixed_plan(state, poses, "dribble")
            if plan is not None:
                return plan
        if self.approach:
            plan = self._approach(state)
            if plan is not None:
                return plan
        if self.corner:
            plan = self._corner(state)
            if plan is not None:
                return plan
        if carrying(state.robot, state.ball):
            self.last_carry = state.stamp
        # a miss is a ball that was in the V a moment ago and is now beside the robot; a ball beside the robot while it curves around to line up is not one
        just_lost = state.stamp - self.last_carry < MISS_WINDOW and missed(state.robot, state.ball)
        stuck_beside = self._stuck_beside(state)
        slip = surprise == "slip"
        if lane_blocked(state.ball, state.goal, self.points, self.limits):
            # something on the field stands in the ball's way to the goal: push it past in the clear direction nearest the goal, which the flow model, never trained with obstacles, does not do; the detour loops around the ball itself, so it goes before the orbit, whose spot behind the ball would fight its own
            plan = self.detour.plan(state, self.points, self.limits, lambda plan: validate_trajectory(plan, state, state.stamp, self.limits))
            if plan is not None:
                self.last_rejection = ""
                self.previous_poses = None
                return plan
        if self.no_away:
            plan = self._orbit(state)
            if plan is not None:
                return plan
        if self.realign and (state.stamp < self.realign_until or just_lost or stuck_beside or slip):
            if slip or state.stamp >= self.realign_until:
                self.realign_reason = "slip" if slip else ""
            poses = realign_poses(state.robot, seen if slip and seen is not None else state.ball)
            name = "realign:slip" if self.realign_reason == "slip" else "realign"
            plan = None if poses is None else self._fixed_plan(state, poses, name)
            if plan is not None:
                if slip or state.stamp >= self.realign_until:
                    self.realign_until = state.stamp + REALIGN_SECONDS
                return plan
            self.realign_until = -math.inf
        # a ball the front camera sees in the V, where the last plan expected it free, is already held: rank with it there, so plans that push it come first
        ball = seen if surprise == "held" else state.ball
        rejection = ""
        try:
            samples = np.asarray(self._sample_candidates(state), float)
            if samples.shape[1:] != (8, 3) or not np.isfinite(samples).all():
                raise ValueError("expected eight finite poses")
            order = [0]
            if len(samples) > 1:
                order = rank(state.robot, samples, ball, state.goal, WAYPOINT_DT, self.previous_poses, side_margin=self.clearing, extras=self.extras, no_away=self.no_away)
            # The safety check is the slow part, so check candidates best first and stop at the first that passes.
            cap = CARRY_SPEED if carrying(state.robot, ball) else MAX_SPEED
            pushed_away = 0
            # on the goal side of the ball, any touch sends it away from the goal, often by the side of the V as the robot turns, which the push model does not see
            wrong_side = self.no_away and goal_side(state.robot, ball, state.goal) > BEHIND
            for index in order:
                candidate = [Pose2D(*p) for p in samples[index]]
                if self.no_away and (pushes_away(state.robot, candidate, ball, state.goal, WAYPOINT_DT) or (wrong_side and comes_close(state.robot, candidate, ball))):
                    pushed_away += 1
                    continue  # never push the ball away from the goal, and do not touch it at all until behind it
                if self.extras and boundary_margin(state.robot, [Pose2D(*p) for p in samples[index]], ball, WAYPOINT_DT, state.goal) < 0:
                    rejection = "every plan pushes the ball out of bounds"
                    continue  # never push the ball out: it cannot be recovered, so the geometric planner, which pushes toward the goal, takes over
                poses = samples[index]
                if self.governor:
                    poses = retime(state.robot, poses, state.robot_velocity[0], cap)
                plan = Trajectory(
                    state.stamp,
                    state.robot,
                    tuple(Pose2D(*p) for p in poses),
                    planner="flow",
                    frame=state.frame,
                )
                rejection = self._reject(plan, state)
                if not rejection:
                    self.last_rejection = ""
                    self.previous_poses = samples[index]
                    self._expect(state, poses)
                    return plan
            if self.no_away and pushed_away == len(order):
                # every sampled plan pushes the ball away from the goal or touches it from the wrong side: back straight off, which leaves the ball where it is, and plan again with room to go around
                plan = self._fixed_plan(state, back_off_poses(state.robot), "backoff:away")
                if plan is not None:
                    return plan
                rejection = "every plan pushes the ball away from the goal"
        except (ValueError, RuntimeError) as exc:
            rejection = str(exc) or type(exc).__name__
        if len(self.points):
            # something on the field (a water bottle in IMG_1128) blocks every plan above: go around it, or push the ball past it in the clear direction nearest the goal
            plan = self.detour.plan(state, self.points, self.limits, lambda plan: validate_trajectory(plan, state, state.stamp, self.limits))
            if plan is not None:
                self.last_rejection = rejection
                self.previous_poses = None
                return plan
        self.last_rejection = rejection
        self.fallbacks += 1
        self.previous_poses = None
        return self.fallback.plan(state)

    def _expect(self, state, poses):
        """Keep where the push model expects the ball at the next replan, relative to the nose, to check against the front camera then (see _front_check)."""
        first = Pose2D(*poses[0])
        v, w = segment_twist(state.robot, first, WAYPOINT_DT)
        pose = integrate(state.robot, v, w, PLAN_DT)
        ball, _, _, _ = predict_ball(state.robot, [pose], state.ball, PLAN_DT, state.goal)
        dx, dy = ball[0] - pose.x, ball[1] - pose.y
        c, s = math.cos(pose.theta), math.sin(pose.theta)
        relative = (c * dx + s * dy, -s * dx + c * dy)
        self.expected = (state.stamp, in_mouth(relative), relative)

    def _front_check(self, state):
        """Compare where the last plan expected the ball now with where the front camera sees it, and return what disagrees, with the ball where the front camera puts it.

        ("slip", ball): the plan expected the ball in the V, and the front camera sees it close beside the robot outside the V's mouth, or not at all (ball is then None).
        On Lemon (Dec 9) the ball slid off a corner of the V while the tracker still had it in the middle, and the robot drove on without it until the ball turned up
        beside it or the 8 s stuck timer fired. The camera in the V sees the slip as it happens, and the robot realigns at once.
        ("held", ball): the plan expected the ball free, and the front camera sees it in the V.
        ("", None): they agree, the ball rolled ahead off the front (the flow model follows it), or there is no fresh front frame or no expectation to check.
        A plan only leaves an expectation when it is a flow or finish plan, so nothing here happens without the front camera or while backing off or realigning.
        """
        expected, self.expected = self.expected, None
        if self.realign_reason != "slip" or state.stamp >= self.realign_until:
            self.front_note = ""
        if (expected is None or state.front_stamp is None or not 0 <= state.stamp - state.front_stamp <= FRONT_FRESH
                or state.stamp - expected[0] > 2 * PLAN_DT):
            return "", None
        expected_in_v = expected[1]
        seen, ball = state.front_ball, None
        if seen is not None:
            c, s = math.cos(state.robot.theta), math.sin(state.robot.theta)
            ball = (state.robot.x + c * seen[0] - s * seen[1], state.robot.y + s * seen[0] + c * seen[1])
        if expected_in_v and seen is None:
            self.front_note = "expected the ball in the V, not in view"
            return "slip", None
        if expected_in_v and abs(math.atan2(seen[1], seen[0])) > V_MOUTH and math.hypot(*seen) < MISS_REACH:
            bearing = math.degrees(math.atan2(seen[1], seen[0]))
            self.front_note = f"expected the ball in the V, seen {abs(bearing):.0f} deg {'left' if bearing > 0 else 'right'} at {math.hypot(*seen):.2f} m"
            return "slip", ball
        if not expected_in_v and seen is not None and in_mouth(seen):
            self.front_note = "expected the ball free, seen in the V"
            return "held", ball
        return "", None

    def _stuck_beside(self, state):
        """Return True once the ball has sat beside the robot without moving for SIDE_STUCK_SECONDS.

        On Lemon (Dec 9, IMG_1113) a ball on the side line stayed pressed against the robot's flank for 40 s while the robot fidgeted beside it. A ball that keeps moving
        while the robot circles it never counts, so this cannot fire in the middle of an ordinary approach.
        """
        ball = np.asarray(state.ball, float)
        if not missed(state.robot, ball):
            self.beside_since = None
            return False
        if self.beside_since is None or np.linalg.norm(ball - self.beside_since[1]) > SIDE_STUCK_DISTANCE:
            self.beside_since = (state.stamp, ball)
            return False
        if state.stamp - self.beside_since[0] < SIDE_STUCK_SECONDS:
            return False
        self.beside_since = None
        return True

    def _corner(self, state):
        """Use the geometric planner's angled push when the ball is too close to a line for the robot to get behind it toward the goal; return None otherwise.

        On Lemon (Dec 9, IMG_1306) the flow model circled a ball 20 cm from the far line for 45 s. The geometric planner pushes it off the line at an angle,
        and once there is room behind it for a straight push at the goal, the flow model plans again.
        """
        ball = np.asarray(state.ball, float)
        aim = np.mean(np.asarray(state.goal, float), axis=0)
        toward = aim - ball
        if np.linalg.norm(toward) < 1e-6:
            return None
        _, turn, _ = self.fallback.push_direction(state, ball, toward / np.linalg.norm(toward))
        if turn == 0.0:
            return None
        plan = self.fallback.plan(state)
        if not plan.planner.startswith(("geometric:approach", "geometric:align", "geometric:push")):
            return None  # no route either: let the flow model try
        if self._reject(plan, state):
            return None
        self.last_rejection = ""
        self.previous_poses = None
        return replace(plan, planner="corner:" + plan.planner.split(":")[1])

    def _approach(self, state):
        """Use the geometric planner to get behind the ball when the robot is on the goal side of it; return None to let the flow model plan.

        On Lemon (Dec 9, IMG_1301) the flow model, facing the ball with its back to the goal, hovered for 45 s nudging the ball instead of going around it, and later pushed a
        replaced ball away from the goal into a corner. The geometric planner routes around the ball with clearance to a point behind it. It hands back to the flow model once
        the robot is lined up behind the ball, and it never holds the robot still: if it cannot find a route (the point behind the ball is off the field), the flow model plans.
        """
        side = goal_side(state.robot, state.ball, state.goal)
        if self.approaching:
            self.approaching = side > HAND_BACK
        else:
            self.approaching = side > TAKE_OVER
        if not self.approaching:
            return None
        plan = self.fallback.plan(state)
        if plan.planner not in ("geometric:approach", "geometric:align"):
            # lined up and pushing ("geometric:push"), or no route around the ball: the flow model plans from here
            self.approaching = False
            return None
        if self._reject(plan, state):
            return None
        self.last_rejection = ""
        self.previous_poses = None
        return replace(plan, planner="approach:" + plan.planner.split(":")[1])

    def _orbit(self, state):
        """Drive around the ball to get behind it when the robot is on its goal side and close; None lets the flow model plan.

        Goes the shorter way around unless that path comes too close to the ball or fails the safety check (a line in the way), then the other way.
        Hands back to the flow model once the robot is behind the ball.
        """
        ball = np.asarray(state.ball, float)
        distance = math.hypot(ball[0] - state.robot.x, ball[1] - state.robot.y)
        if distance > ORBIT_RANGE or goal_side(state.robot, ball, state.goal) <= BEHIND:
            self.orbit_direction = None
            return None
        aim = np.mean(np.asarray(state.goal, float), axis=0)
        behind = math.atan2(ball[1] - aim[1], ball[0] - aim[0])  # the angle, seen from the ball, of the point straight behind it
        here = math.atan2(state.robot.y - ball[1], state.robot.x - ball[0])
        # near a line the point straight behind the ball may be off the field; aim for the reachable point closest to it, and push diagonally from there
        for offset in sorted({0.0, *(k * math.radians(15) for k in range(-5, 6))}, key=abs):
            angle = behind + offset
            spot = Pose2D(ball[0] + ORBIT_RADIUS * math.cos(angle), ball[1] + ORBIT_RADIUS * math.sin(angle), 0.0)
            if self.limits.contains(spot, state.goal):
                behind = angle
                break
        shorter = 1.0 if math.remainder(behind - here, math.tau) > 0 else -1.0
        # keep the direction once started: near a line the short way can look open for a moment and turn the robot back (sim check, ball 25 cm from a side line)
        first = self.orbit_direction or shorter
        for direction in (first, -first):
            poses = orbit_poses(state.robot, ball, behind, direction)
            if comes_close(state.robot, [Pose2D(*p) for p in poses], ball, clearance=CLEARANCE - 0.02):
                continue
            plan = self._fixed_plan(state, poses, "orbit")
            if plan is not None:
                self.orbit_direction = direction
                return plan
        self.orbit_direction = None
        return None

    def _fixed_plan(self, state, poses, name):
        """A plan from fixed poses if it passes the safety check, otherwise None."""
        plan = Trajectory(state.stamp, state.robot, tuple(Pose2D(*p) for p in poses), planner=name, frame=state.frame)
        if self._reject(plan, state):
            return None
        self.last_rejection = ""
        self.previous_poses = None
        return plan

    def _sample_candidates(self, state):
        start = time.perf_counter()
        try:
            features = state_to_features(state)
            return self.sampler.sample_features(features, state.ball, state.goal, self.candidates)
        finally:
            self.last_inference_seconds = time.perf_counter() - start

    def _sample_waypoints(self, state):
        """One sample, for scripts that look at a single plan."""
        return self._sample_candidates(state)[0]
