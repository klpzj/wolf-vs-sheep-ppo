from __future__ import annotations

import torch
import torch.nn as nn

from wvs_ppo.models.transformer_policy import TanhNormal


class MLPActorCritic(nn.Module):
    """Debug fallback policy. The main trainer uses TransformerActorCritic."""

    def __init__(self, token_count: int, feature_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        input_dim = token_count * feature_dim
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if obs.dim() == 2:
            obs = obs.unsqueeze(0)
        h = self.net(obs.float())
        mean = self.actor_mean(h)
        log_std = self.log_std.expand_as(mean)
        return mean, log_std, self.critic(h).squeeze(-1)

    def distribution(self, obs: torch.Tensor) -> tuple[TanhNormal, torch.Tensor]:
        mean, log_std, value = self.forward(obs)
        return TanhNormal(mean, log_std), value
