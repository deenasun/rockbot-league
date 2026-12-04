"""Two policies that predict a whole chunk of waypoints at once. Both are plain MLPs built on the same trunk.

MSEPolicy predicts the chunk directly from the state, trained with mean squared error. When the demonstrations disagree, for example some go left around the ball and some go right, it predicts their average.

FlowMatchingPolicy instead learns to turn random noise into a chunk. Picture a straight line from a noise sample x_0 (at t = 0) to a demonstrated chunk a (at t = 1): x_t = (1 - t) x_0 + t a. The network learns the velocity v(x_t, t, s) that moves along that line, trained with ||v(x_t, t, s) - (a - x_0)||^2. To sample, it starts from fresh noise and takes num_steps Euler steps along the learned velocity.

A single Euler step from t = 0 lands on E[a | s], which is the same average the MSE policy predicts. More steps let each sample settle on one of the options, such as going left or going right.
"""

import math
from typing import Literal

import torch
from torch import nn

PolicyType = Literal["flow", "mse"]


def mlp(in_dim, hidden_dims, out_dim):
    layers = []
    for width in hidden_dims:
        layers += [nn.Linear(in_dim, width), nn.SiLU()]
        in_dim = width
    layers.append(nn.Linear(in_dim, out_dim))
    return nn.Sequential(*layers)


def time_embedding(t, dim):
    """Encode the time t in [0, 1] as sines and cosines at dim / 2 frequencies, spaced evenly on a log scale from 1 to 1000."""
    frequencies = torch.exp(torch.linspace(0.0, math.log(1000.0), dim // 2, device=t.device))
    angles = t[:, None] * frequencies[None, :]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class MSEPolicy(nn.Module):
    policy_type = "mse"

    def __init__(self, state_dim, action_dim, chunk_size, hidden_dims=(512, 512, 512)):
        super().__init__()
        self.state_dim, self.action_dim, self.chunk_size = state_dim, action_dim, chunk_size
        self.network = mlp(state_dim, hidden_dims, chunk_size * action_dim)

    def compute_loss(self, state, action, noise=None, t=None):
        prediction = self.network(state)
        return ((prediction - action.flatten(1)) ** 2).mean()

    def sample_actions(self, state, num_steps=1, noise=None):
        return self.network(state).view(-1, self.chunk_size, self.action_dim)


class FlowMatchingPolicy(nn.Module):
    policy_type = "flow"

    def __init__(self, state_dim, action_dim, chunk_size, hidden_dims=(512, 512, 512), time_dim=32):
        super().__init__()
        self.state_dim, self.action_dim, self.chunk_size, self.time_dim = (
            state_dim,
            action_dim,
            chunk_size,
            time_dim,
        )
        self.network = mlp(
            state_dim + chunk_size * action_dim + time_dim, hidden_dims, chunk_size * action_dim
        )

    def velocity(self, state, x, t):
        return self.network(torch.cat([state, x, time_embedding(t, self.time_dim)], dim=1))

    def compute_loss(self, state, action, noise=None, t=None):
        """Compute the flow-matching loss. noise and t are drawn at random unless passed in. Validation passes fixed values so its loss is repeatable."""
        action = action.flatten(1)
        noise = torch.randn_like(action) if noise is None else noise
        t = torch.rand(len(action), device=action.device) if t is None else t
        x_t = (1 - t[:, None]) * noise + t[:, None] * action
        return ((self.velocity(state, x_t, t) - (action - noise)) ** 2).mean()

    def sample_actions(self, state, num_steps=10, noise=None):
        size = self.chunk_size * self.action_dim
        x = (
            torch.randn(len(state), size, device=state.device)
            if noise is None
            else noise.view(len(state), size)
        )
        dt = 1.0 / num_steps
        for step in range(num_steps):
            t = torch.full((len(state),), step * dt, device=state.device)
            x = x + dt * self.velocity(state, x, t)
        return x.view(-1, self.chunk_size, self.action_dim)


def build_policy(
    policy_type, *, state_dim, action_dim, chunk_size, hidden_dims=(512, 512, 512), time_dim=32
):
    if policy_type == "mse":
        return MSEPolicy(state_dim, action_dim, chunk_size, tuple(hidden_dims))
    if policy_type == "flow":
        return FlowMatchingPolicy(state_dim, action_dim, chunk_size, tuple(hidden_dims), time_dim)
    raise ValueError(f"unknown policy type {policy_type!r}; expected 'flow' or 'mse'")
