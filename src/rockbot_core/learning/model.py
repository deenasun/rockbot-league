"""Two policies over a flattened waypoint chunk, both plain MLPs on the same trunk.

MSEPolicy regresses the chunk from the state. FlowMatchingPolicy learns a velocity field v(x_t, t, s) that carries
Gaussian noise x_0 at t = 0 to a demonstrated chunk a at t = 1 along x_t = (1 - t) x_0 + t a, trained with
||v(x_t, t, s) - (a - x_0)||^2 and sampled with num_steps Euler steps. One Euler step from t = 0 lands on
E[a | s], the MSE answer; more steps let a sample commit to one mode.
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
    """Sines and cosines of t in [0, 1] at dim / 2 frequencies spaced geometrically from 1 to 1000."""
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
        """noise and t are drawn fresh unless given, as validation does to make its loss repeatable."""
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
