"""Run a trained checkpoint as a planner the navigator can use, and count how often it falls back to the geometric planner."""

import math
import time

import numpy as np

from ..control import validate_trajectory
from ..planners.flow import FlowSampler
from ..planning import GeometricPlanner
from ..field import WAYPOINT_DT
from ..types import Pose2D, State, Trajectory
from .features import state_to_features
from .push_model import FRONT_CONE, SIDE_REACH, rank, side_contact
from .finish import at_line, finish_poses, finished, hold_poses, should_leave_goal
from .governor import CARRY_SPEED, MAX_SPEED, carrying, retime
from .recovery import BACK_SECONDS, StuckRecovery, back_off_poses, clear_poses


CLEAR_SECONDS = 1.5  # how long a clearing move lasts once started: about 15 cm at the back-off speed


def beside(robot, ball):
    """Return True if the ball is close beside the robot, outside the V's mouth, where the side of the guide would hit it."""
    offset = np.asarray(ball, float) - (robot.x, robot.y)
    bearing = abs(math.remainder(math.atan2(offset[1], offset[0]) - robot.theta, math.tau))
    return float(np.linalg.norm(offset)) < SIDE_REACH + 0.04 and FRONT_CONE < bearing < math.radians(135)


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
        # Step away from a ball beside the robot when every sampled plan would slap it with the side of the guide (see recovery.clear_poses).
        self.clearing = clearing
        self.clear_until = -math.inf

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
        if state.stamp < self.clear_until:
            plan = self._fixed_plan(state, clear_poses(state.robot, state.ball), "clear")
            if plan is not None:
                return plan
            self.clear_until = -math.inf
        rejection = ""
        try:
            samples = np.asarray(self._sample_candidates(state), float)
            if samples.shape[1:] != (8, 3) or not np.isfinite(samples).all():
                raise ValueError("expected eight finite poses")
            order = [0]
            if len(samples) > 1:
                order = rank(state.robot, samples, state.ball, state.goal, WAYPOINT_DT, self.previous_poses)
            # The safety check is the slow part, so check candidates best first and stop at the first that passes.
            if self.clearing and len(samples) > 1 and beside(state.robot, state.ball) and side_contact(
                state.robot, [Pose2D(*p) for p in samples[order[0]]], state.ball, WAYPOINT_DT
            ):
                # slapping plans rank last, so the best one slapping means they all do: step away from the ball and line up again
                plan = self._fixed_plan(state, clear_poses(state.robot, state.ball), "clear")
                if plan is not None:
                    self.clear_until = state.stamp + CLEAR_SECONDS
                    return plan
            cap = CARRY_SPEED if carrying(state.robot, state.ball) else MAX_SPEED
            for index in order:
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
