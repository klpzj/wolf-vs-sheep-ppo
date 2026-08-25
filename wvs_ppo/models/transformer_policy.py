from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal


class TanhNormal:
    def __init__(self, mean: torch.Tensor, log_std: torch.Tensor):
        self.mean = mean
        self.log_std = log_std.clamp(-5.0, 2.0)
        self.std = self.log_std.exp()
        self.normal = Normal(self.mean, self.std)

    @property
    def mode(self) -> torch.Tensor:
        return torch.tanh(self.mean)

    def sample(self) -> torch.Tensor:
        return torch.tanh(self.normal.rsample())

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        actions = torch.nan_to_num(actions, nan=0.0, posinf=0.999999, neginf=-0.999999)
        actions = actions.clamp(-0.999999, 0.999999)
        raw_actions = 0.5 * (torch.log1p(actions) - torch.log1p(-actions))
        log_prob = self.normal.log_prob(raw_actions) - torch.log(1.0 - actions.pow(2) + 1e-6)
        return torch.nan_to_num(log_prob.sum(dim=-1), nan=-100.0, posinf=100.0, neginf=-100.0)

    def entropy(self) -> torch.Tensor:
        return self.normal.entropy().sum(dim=-1)


class TransformerActorCritic(nn.Module):
    def __init__(
        self,
        token_count: int,
        feature_dim: int,
        action_dim: int,
        d_model: int = 128,
        n_head: int = 4,
        n_layer: int = 2,
        ff_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        if feature_dim < 2:
            raise ValueError("feature_dim must include one token-kind column plus features")
        self.token_count = int(token_count)
        self.feature_dim = int(feature_dim)
        self.action_dim = int(action_dim)
        self.d_model = int(d_model)

        self.feature_proj = nn.Sequential(
            nn.Linear(self.feature_dim - 1, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.type_embedding = nn.Embedding(8, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.position_embedding = nn.Parameter(torch.zeros(1, self.token_count + 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layer)
        self.actor_mean = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, action_dim),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))
        self.critic = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=1.0)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if obs.dim() == 2:
            obs = obs.unsqueeze(0)
        if obs.dim() != 3:
            raise ValueError(f"Expected obs shape [B,T,F] or [T,F], got {tuple(obs.shape)}")
        if obs.size(1) != self.token_count or obs.size(2) != self.feature_dim:
            raise ValueError(f"Unexpected obs shape {tuple(obs.shape)}")

        token_type = obs[..., 0].long().clamp(min=0, max=self.type_embedding.num_embeddings - 1)
        features = obs[..., 1:].float()
        x = self.feature_proj(features) + self.type_embedding(token_type)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.position_embedding[:, : x.size(1)]
        encoded = self.encoder(x)
        pooled = encoded[:, 0]
        raw_mean = self.actor_mean(pooled)
        # A bounded Gaussian mean avoids tanh-saturation log-prob explosions.
        mean = 5.0 * torch.tanh(raw_mean / 5.0)
        log_std = self.log_std.expand_as(mean)
        value = self.critic(pooled).squeeze(-1)
        return mean, log_std, value

    def distribution(self, obs: torch.Tensor) -> tuple[TanhNormal, torch.Tensor]:
        mean, log_std, value = self.forward(obs)
        return TanhNormal(mean, log_std), value
