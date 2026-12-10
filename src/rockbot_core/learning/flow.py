"""Run a trained checkpoint as a planner the navigator can use, and count how often it falls back to the geometric planner."""

import math
import time
from dataclasses import replace

import numpy as np

from ..control import validate_trajectory
from ..planners.flow import FlowSampler
from ..planning import GeometricPlanner
from ..field import WAYPOINT_DT
from ..types import Pose2D, State, Trajectory
from .features import state_to_features
from .push_model import boundary_margin, rank
from .dribble import dribble_poses
from .finish import at_line, finish_poses, finished, goal_side, hold_poses, should_leave_goal
from .governor import CARRY_SPEED, MAX_SPEED, carrying, retime
from .recovery import BACK_SECONDS, REALIGN_SECONDS, StuckRecovery, back_off_poses, missed, realign_poses


TAKE_OVER = -0.05  # meters: a robot this far behind the ball, or less, measured toward the goal, is on the wrong side and the geometric planner takes over
HAND_BACK = -0.18  # it hands back to the flow model once the robot is this far behind the ball
SIDE_STUCK_SECONDS = 8.0  # a ball beside the robot that has not moved for this long gets the realign move too (4 s fired in ordinary play in the sim; the lab standoff lasted 40 s)
SIDE_STUCK_DISTANCE = 0.04  # the ball moving less than this counts as not moving
MISS_WINDOW = 1.5  # seconds after the ball was last in the V during which a ball beside the robot counts as just missed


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
        # Get behind the ball with the geometric planner when the robot is on the goal side of it (see _approach).
        self.approach = approach
        self.approaching = False
        # Push a ball that sits too close to a line for a straight push at an angle first (see _corner).
        self.corner = corner
        # Carry a ball held in the V toward the goal along gentle arcs (see dribble).
        self.dribble = dribble
        # False ranks and checks plans as on Dec 6: no continuity, side or boundary terms, and no out-of-bounds skip
        self.extras = extras

    def plan(self, state: State) -> Trajectory:
        if not state.valid or not state.finite():
            raise ValueError("valid finite state required")
        self.plans += 1
        if self.recovery is not None and self.recovery.update(state):
            plan = Trajectory(
                state.stamp,
                state.robot,
                tuple(Pose2D(*p) for p in back_off_poses(state.robot)),
                planner="backoff",
                frame=state.frame,
            )
            rejection = validate_trajectory(plan, state, state.stamp, self.limits)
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
                rejection = validate_trajectory(plan, state, state.stamp, self.limits)
                if not rejection:
                    self.last_rejection = ""
                    self.previous_poses = None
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
        if self.realign and (state.stamp < self.realign_until or just_lost or stuck_beside):
            poses = realign_poses(state.robot, state.ball)
            plan = None if poses is None else self._fixed_plan(state, poses, "realign")
            if plan is not None:
                if state.stamp >= self.realign_until:
                    self.realign_until = state.stamp + REALIGN_SECONDS
                return plan
            self.realign_until = -math.inf
        rejection = ""
        try:
            samples = np.asarray(self._sample_candidates(state), float)
            if samples.shape[1:] != (8, 3) or not np.isfinite(samples).all():
                raise ValueError("expected eight finite poses")
            order = [0]
            if len(samples) > 1:
                order = rank(state.robot, samples, state.ball, state.goal, WAYPOINT_DT, self.previous_poses, side_margin=self.clearing, extras=self.extras)
            # The safety check is the slow part, so check candidates best first and stop at the first that passes.
            cap = CARRY_SPEED if carrying(state.robot, state.ball) else MAX_SPEED
            for index in order:
                if self.extras and boundary_margin(state.robot, [Pose2D(*p) for p in samples[index]], state.ball, WAYPOINT_DT, state.goal) < 0:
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
                rejection = validate_trajectory(plan, state, state.stamp, self.limits)
                if not rejection:
                    self.last_rejection = ""
                    self.previous_poses = samples[index]
                    return plan
        except (ValueError, RuntimeError) as exc:
            rejection = str(exc) or type(exc).__name__
        self.last_rejection = rejection
        self.fallbacks += 1
        self.previous_poses = None
        return self.fallback.plan(state)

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
        if validate_trajectory(plan, state, state.stamp, self.limits):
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
        if validate_trajectory(plan, state, state.stamp, self.limits):
            return None
        self.last_rejection = ""
        self.previous_poses = None
        return replace(plan, planner="approach:" + plan.planner.split(":")[1])

    def _fixed_plan(self, state, poses, name):
        """A plan from fixed poses if it passes the safety check, otherwise None."""
        plan = Trajectory(state.stamp, state.robot, tuple(Pose2D(*p) for p in poses), planner=name, frame=state.frame)
        if validate_trajectory(plan, state, state.stamp, self.limits):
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
