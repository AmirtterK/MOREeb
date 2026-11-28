"""Actor-critic networks (separate actor and critic MLPs, Gaussian policy).

The architecture description returned by `arch()` is what the frontend draws, so the visualisation always
matches the network that is really being trained.
"""
from __future__ import annotations

import os
import numpy as np
import torch
import torch.nn as nn


def _init(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCritic(nn.Module):
    ACTION_NAMES = ("throttle", "steering", "brake")

    def __init__(self, obs_dim: int, act_dim: int = 3, hidden=(64, 64), log_std_init: float = -0.7):
        super().__init__()
        self.obs_dim, self.act_dim, self.hidden = obs_dim, act_dim, tuple(hidden)
        dims = [obs_dim, *hidden]
        self.actor_body = nn.ModuleList([_init(nn.Linear(a, b), np.sqrt(2)) for a, b in zip(dims[:-1], dims[1:])])
        self.actor_out = _init(nn.Linear(hidden[-1], act_dim), 0.01)
        self.critic_body = nn.ModuleList([_init(nn.Linear(a, b), np.sqrt(2)) for a, b in zip(dims[:-1], dims[1:])])
        self.critic_out = _init(nn.Linear(hidden[-1], 1), 1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(os.environ.get('MOREEB_LOG_STD', log_std_init))))
        # Initial prior (an initialisation choice, not scripted driving): start with the brake released and a
        # moderate throttle so episodes are not spent parked. Everything else is learned.
        with torch.no_grad():
            self.actor_out.bias.copy_(torch.tensor([float(os.environ.get('MOREEB_THR_BIAS', '0.5')), 0.0, -1.2][:act_dim]))

    # ------------------------------------------------------------------ forward
    def actor_forward(self, obs: torch.Tensor, acts: list | None = None) -> torch.Tensor:
        x = obs
        for lyr in self.actor_body:
            x = torch.tanh(lyr(x))
            if acts is not None:
                acts.append(x)
        return self.actor_out(x)

    def value(self, obs: torch.Tensor, acts: list | None = None) -> torch.Tensor:
        x = obs
        for lyr in self.critic_body:
            x = torch.tanh(lyr(x))
            if acts is not None:
                acts.append(x)
        return self.critic_out(x).squeeze(-1)

    def dist(self, obs: torch.Tensor):
        mean = self.actor_forward(obs)
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))

    def evaluate(self, obs: torch.Tensor, raw_actions: torch.Tensor):
        d = self.dist(obs)
        return d.log_prob(raw_actions).sum(-1), d.entropy().sum(-1), self.value(obs)

    # --------------------------------------------------------------------- acting
    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False, with_acts: bool = True) -> dict:
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        a_acts: list = []
        c_acts: list = []
        mean = self.actor_forward(o, a_acts if with_acts else None)
        std = self.log_std.exp()
        raw = mean if deterministic else mean + std * torch.randn_like(mean)
        logp = torch.distributions.Normal(mean, std.expand_as(mean)).log_prob(raw).sum(-1)
        v = self.value(o, c_acts if with_acts else None)
        out = {"raw": raw[0].numpy(), "logp": float(logp), "value": float(v), "mean": mean[0].numpy(),
               "action": self.to_env_action(raw[0].numpy())}
        if with_acts:
            out["acts"] = {"actor": [a[0].numpy() for a in a_acts], "critic": [c[0].numpy() for c in c_acts]}
        return out

    @staticmethod
    def to_env_action(raw: np.ndarray) -> np.ndarray:
        a = np.clip(raw, -1.0, 1.0)
        return np.array([(a[0] + 1) / 2, a[1], (a[2] + 1) / 2], dtype=np.float32)

    def arch(self) -> dict:
        return {
            "obs_dim": self.obs_dim,
            "actor": [self.obs_dim, *self.hidden, self.act_dim],
            "critic": [self.obs_dim, *self.hidden, 1],
            "activation": "tanh",
            "actions": list(self.ACTION_NAMES),
            "parameters": int(sum(p.numel() for p in self.parameters())),
        }
