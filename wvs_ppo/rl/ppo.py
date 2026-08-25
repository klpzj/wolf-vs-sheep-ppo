from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from wvs_ppo.config import ModelConfig, PPOConfig, dataclass_from_dict
from wvs_ppo.models.transformer_policy import TransformerActorCritic
from wvs_ppo.rl.rollout_buffer import VectorRolloutBuffer


def _sanitize_tanh_actions(actions: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(actions, nan=0.0, posinf=0.999999, neginf=-0.999999).clamp(
        -0.999999,
        0.999999,
    )


def _model_parameters_are_finite(model: torch.nn.Module) -> bool:
    return all(bool(torch.isfinite(param).all().detach().cpu()) for param in model.parameters())


def _model_gradients_are_finite(model: torch.nn.Module) -> bool:
    for param in model.parameters():
        if param.grad is not None and not bool(torch.isfinite(param.grad).all().detach().cpu()):
            return False
    return True


def _snapshot_parameters(model: torch.nn.Module) -> list[torch.Tensor]:
    return [param.detach().clone() for param in model.parameters()]


def _restore_parameters(model: torch.nn.Module, snapshot: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for param, value in zip(model.parameters(), snapshot):
            param.copy_(value)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class PPOAgent:
    def __init__(
        self,
        obs_shape: Tuple[int, int],
        action_dim: int,
        model_config: ModelConfig | None = None,
        ppo_config: PPOConfig | None = None,
        device: str | torch.device = "auto",
    ):
        self.obs_shape = tuple(obs_shape)
        self.action_dim = int(action_dim)
        self.model_config = model_config or ModelConfig()
        self.ppo_config = ppo_config or PPOConfig()
        self.device = resolve_device(device) if isinstance(device, str) else device
        self.model = TransformerActorCritic(
            token_count=self.obs_shape[0],
            feature_dim=self.obs_shape[1],
            action_dim=self.action_dim,
            d_model=self.model_config.d_model,
            n_head=self.model_config.n_head,
            n_layer=self.model_config.n_layer,
            ff_dim=self.model_config.ff_dim,
            dropout=self.model_config.dropout,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(self.ppo_config.learning_rate), eps=1e-5)

    def act_batch(self, obs: np.ndarray, deterministic: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.model.eval()
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            dist, values = self.model.distribution(obs_t)
            if deterministic:
                actions_t = dist.mode
            else:
                actions_t = dist.sample()
            # Keep PPO log-probs matched to the sampled tanh action. The environment
            # projects oversized vectors to the unit acceleration disk before physics.
            actions_t = _sanitize_tanh_actions(actions_t)
            log_probs_t = dist.log_prob(actions_t)
        return (
            actions_t.cpu().numpy().astype(np.float32),
            log_probs_t.cpu().numpy().astype(np.float32),
            values.cpu().numpy().astype(np.float32),
        )

    def act(self, obs: np.ndarray, deterministic: bool = False) -> tuple[np.ndarray, float, float]:
        actions, log_probs, values = self.act_batch(obs[None, ...], deterministic=deterministic)
        return actions[0].astype(np.float32, copy=False), float(log_probs[0]), float(values[0])

    def value_batch(self, obs: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            _, _, values = self.model(obs_t)
        return values.cpu().numpy().astype(np.float32)

    def update(self, buffer: VectorRolloutBuffer) -> Dict[str, float]:
        cfg = self.ppo_config
        batch = buffer.as_tensors(self.device)
        if not _model_parameters_are_finite(self.model):
            raise FloatingPointError("PPO model parameters contain NaN/Inf before update; restart from a clean checkpoint.")

        obs = torch.nan_to_num(batch.obs, nan=0.0, posinf=1.0, neginf=-1.0)
        actions = torch.nan_to_num(batch.actions, nan=0.0, posinf=0.999999, neginf=-0.999999).clamp(
            -0.999999,
            0.999999,
        )
        old_log_probs = torch.nan_to_num(batch.old_log_probs, nan=0.0, posinf=20.0, neginf=-20.0).clamp(-100.0, 100.0)
        returns = torch.nan_to_num(batch.returns, nan=0.0, posinf=1e6, neginf=-1e6)
        old_values = torch.nan_to_num(batch.old_values, nan=0.0, posinf=1e6, neginf=-1e6)
        advantages = torch.nan_to_num(batch.advantages, nan=0.0, posinf=1e6, neginf=-1e6)
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        total_size = actions.shape[0]
        minibatch_size = min(int(cfg.minibatch_size), total_size)
        stats: Dict[str, list[float]] = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_fraction": [],
            "grad_norm": [],
            "loss": [],
            "skipped_minibatches": [],
        }

        self.model.train()
        for _ in range(int(cfg.ppo_epochs)):
            epoch_kls: list[float] = []
            stop_early = False
            indices = torch.randperm(total_size, device=self.device)
            for start in range(0, total_size, minibatch_size):
                mb_idx = indices[start : start + minibatch_size]
                if not _model_parameters_are_finite(self.model):
                    raise FloatingPointError("PPO model parameters became NaN/Inf during update.")
                dist, values = self.model.distribution(obs[mb_idx])
                values = torch.nan_to_num(values, nan=0.0, posinf=1e6, neginf=-1e6)
                new_log_probs = dist.log_prob(actions[mb_idx]).clamp(-100.0, 100.0)
                entropy = torch.nan_to_num(dist.entropy(), nan=0.0, posinf=20.0, neginf=-20.0).mean()
                if not (
                    torch.isfinite(new_log_probs).all()
                    and torch.isfinite(values).all()
                    and torch.isfinite(entropy)
                ):
                    stats["skipped_minibatches"].append(1.0)
                    continue

                log_ratio = (new_log_probs - old_log_probs[mb_idx]).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                mb_adv = advantages[mb_idx]
                unclipped = ratio * mb_adv
                clipped = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv
                policy_loss = -torch.min(unclipped, clipped).mean()

                if float(cfg.value_clip_eps) > 0.0:
                    mb_old_values = old_values[mb_idx]
                    mb_returns = returns[mb_idx]
                    value_delta = (values - mb_old_values).clamp(-float(cfg.value_clip_eps), float(cfg.value_clip_eps))
                    clipped_values = mb_old_values + value_delta
                    if float(cfg.value_huber_beta) > 0.0:
                        value_loss_unclipped = F.smooth_l1_loss(
                            values,
                            mb_returns,
                            reduction="none",
                            beta=float(cfg.value_huber_beta),
                        )
                        value_loss_clipped = F.smooth_l1_loss(
                            clipped_values,
                            mb_returns,
                            reduction="none",
                            beta=float(cfg.value_huber_beta),
                        )
                    else:
                        value_loss_unclipped = (values - mb_returns).pow(2)
                        value_loss_clipped = (clipped_values - mb_returns).pow(2)
                    value_loss = torch.max(value_loss_unclipped, value_loss_clipped).mean()
                else:
                    if float(cfg.value_huber_beta) > 0.0:
                        value_loss = F.smooth_l1_loss(values, returns[mb_idx], beta=float(cfg.value_huber_beta))
                    else:
                        value_loss = F.mse_loss(values, returns[mb_idx])
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
                if not torch.isfinite(loss):
                    self.optimizer.zero_grad(set_to_none=True)
                    stats["skipped_minibatches"].append(1.0)
                    continue

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(cfg.max_grad_norm))
                if not torch.isfinite(grad_norm) or not _model_gradients_are_finite(self.model):
                    self.optimizer.zero_grad(set_to_none=True)
                    stats["skipped_minibatches"].append(1.0)
                    continue
                param_snapshot = _snapshot_parameters(self.model)
                self.optimizer.step()
                if not _model_parameters_are_finite(self.model):
                    _restore_parameters(self.model, param_snapshot)
                    self.optimizer.state.clear()
                    stats["skipped_minibatches"].append(1.0)
                    continue

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().clamp_min(0.0)
                    clip_fraction = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean()
                    approx_kl_value = float(approx_kl.detach().cpu())
                    epoch_kls.append(approx_kl_value)
                    if float(cfg.target_kl) > 0.0 and approx_kl_value > float(cfg.target_kl):
                        stop_early = True
                stats["policy_loss"].append(float(policy_loss.detach().cpu()))
                stats["value_loss"].append(float(value_loss.detach().cpu()))
                stats["entropy"].append(float(entropy.detach().cpu()))
                stats["approx_kl"].append(float(approx_kl.detach().cpu()))
                stats["clip_fraction"].append(float(clip_fraction.detach().cpu()))
                stats["grad_norm"].append(float(grad_norm.detach().cpu()))
                stats["loss"].append(float(loss.detach().cpu()))
                stats["skipped_minibatches"].append(0.0)
                if stop_early:
                    break

            if stop_early or (epoch_kls and float(np.mean(epoch_kls)) > float(cfg.target_kl)):
                break

        result = {name: float(np.mean(values)) if values else 0.0 for name, values in stats.items()}
        with torch.no_grad():
            value_errors = returns - old_values
            return_var = torch.var(returns, unbiased=False)
            if float(return_var.detach().cpu()) > 1e-8:
                explained = 1.0 - torch.var(value_errors, unbiased=False) / (return_var + 1e-8)
                result["explained_variance"] = float(explained.detach().cpu())
            else:
                result["explained_variance"] = 0.0
        return result

    def save(self, path: str | Path, metadata: Dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "obs_shape": self.obs_shape,
            "action_dim": self.action_dim,
            "model_config": asdict(self.model_config),
            "ppo_config": asdict(self.ppo_config),
            "metadata": metadata or {},
        }
        torch.save(payload, path)

    def load(self, path: str | Path, load_optimizer: bool = True) -> Dict[str, Any]:
        payload = torch.load(path, map_location=self.device)
        self.model.load_state_dict(payload["model_state_dict"])
        if load_optimizer and "optimizer_state_dict" in payload:
            try:
                self.optimizer.load_state_dict(payload["optimizer_state_dict"])
            except ValueError:
                pass
        return payload.get("metadata", {})

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "auto",
        load_optimizer: bool = False,
    ) -> "PPOAgent":
        torch_device = resolve_device(device) if isinstance(device, str) else device
        payload = torch.load(path, map_location=torch_device)
        model_cfg = dataclass_from_dict(ModelConfig, payload.get("model_config"))
        ppo_cfg = dataclass_from_dict(PPOConfig, payload.get("ppo_config"))
        agent = cls(tuple(payload["obs_shape"]), int(payload["action_dim"]), model_cfg, ppo_cfg, torch_device)
        agent.model.load_state_dict(payload["model_state_dict"])
        if load_optimizer and "optimizer_state_dict" in payload:
            try:
                agent.optimizer.load_state_dict(payload["optimizer_state_dict"])
            except ValueError:
                pass
        return agent
