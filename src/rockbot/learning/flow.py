"""Small conditional flow-matching experiment, loaded only when requested."""

import math

import numpy as np
import torch
from torch import nn

from ..control import validate_trajectory
from ..dataset import state_features
from ..geometry import wrap
from ..planning import GeometricPlanner
from ..types import Pose2D, Trajectory


class FlowModel(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(45, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 32),
        )

    def forward(self, x, time, condition):
        return self.net(torch.cat([x, time, condition], dim=-1))


def flow_loss(model, condition, target):
    noise = torch.randn_like(target)
    time = torch.rand(len(target), 1, device=target.device)
    interpolated = (1 - time) * noise + time * target
    return torch.mean((model(interpolated, time, condition) - (target - noise)) ** 2)


@torch.inference_mode()
def sample(model, condition, steps=10, generator=None):
    if steps < 1:
        raise ValueError("Euler step count must be positive")
    x = torch.randn(len(condition), 32, device=condition.device, generator=generator)
    for i in range(steps):
        time = torch.full((len(condition), 1), i / steps, device=x.device)
        x += model(x, time, condition) / steps
    return x.reshape(-1, 8, 4)


class FlowPlanner:
    def __init__(self, checkpoint, limits, steps=10, seed=106, ball_radius=0.035):
        # Only use checkpoints your team generated; never load arbitrary pickle objects.
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload.get("schema_version") != 1:
            raise ValueError("unsupported flow checkpoint schema")
        self.width, self.height = payload["width"], payload["height"]
        if not (
            math.isclose(self.width, limits.field_width)
            and math.isclose(self.height, limits.field_height)
        ):
            raise ValueError("checkpoint field dimensions do not match configured field")
        if steps < 1:
            raise ValueError("Euler step count must be positive")
        self.model = FlowModel(payload["hidden"])
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.steps, self.limits = steps, limits
        self.generator = torch.Generator().manual_seed(seed)
        self.fallback = GeometricPlanner(limits, ball_radius=ball_radius)
        self.last_rejection = ""

    def plan(self, state):
        if not state.valid or not state.finite():
            raise ValueError("valid finite state required")
        condition = torch.from_numpy(state_features(state, self.width, self.height))[None]
        values = sample(self.model, condition, self.steps, self.generator)[0].numpy()
        self.last_rejection = ""
        if not np.isfinite(values).all() or np.any(np.linalg.norm(values[:, 2:], axis=1) < 0.05):
            self.last_rejection = "invalid learned heading or coordinates"
        else:
            poses = tuple(
                Pose2D(
                    state.robot.x + float(x) * self.width,
                    state.robot.y + float(y) * self.height,
                    wrap(state.robot.theta + math.atan2(float(s), float(c))),
                )
                for x, y, s, c in values
            )
            plan = Trajectory(state.stamp, state.robot, poses, planner="flow", frame=state.frame)
            self.last_rejection = validate_trajectory(plan, state, state.stamp, self.limits)
            if not self.last_rejection:
                return plan
        return self.fallback.plan(state)
