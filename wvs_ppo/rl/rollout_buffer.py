from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch

from wvs_ppo.rl.gae import compute_gae


@dataclass
class RolloutBatch:
    obs: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    old_values: torch.Tensor


class VectorRolloutBuffer:
    def __init__(self, rollout_steps: int, num_envs: int, obs_shape: Tuple[int, int], action_dim: int):
        self.rollout_steps = int(rollout_steps)
        self.num_envs = int(num_envs)
        self.obs_shape = tuple(obs_shape)
        self.action_dim = int(action_dim)
        self.reset()

    def reset(self) -> None:
        shape = (self.rollout_steps, self.num_envs, *self.obs_shape)
        self.obs = np.zeros(shape, dtype=np.float32)
        self.actions = np.zeros((self.rollout_steps, self.num_envs, self.action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.rollout_steps, self.num_envs), dtype=np.float32)
        self.dones = np.zeros((self.rollout_steps, self.num_envs), dtype=np.bool_)
        self.log_probs = np.zeros((self.rollout_steps, self.num_envs), dtype=np.float32)
        self.values = np.zeros((self.rollout_steps, self.num_envs), dtype=np.float32)
        self.advantages = np.zeros((self.rollout_steps, self.num_envs), dtype=np.float32)
        self.returns = np.zeros((self.rollout_steps, self.num_envs), dtype=np.float32)
        self.pos = 0
        self.full = False

    def add(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
    ) -> None:
        if self.pos >= self.rollout_steps:
            raise RuntimeError("RolloutBuffer overflow")
        self.obs[self.pos] = obs.astype(np.float32, copy=False)
        self.actions[self.pos] = actions.astype(np.float32, copy=False)
        self.rewards[self.pos] = rewards.astype(np.float32, copy=False)
        self.dones[self.pos] = dones.astype(np.bool_, copy=False)
        self.log_probs[self.pos] = log_probs.astype(np.float32, copy=False)
        self.values[self.pos] = values.astype(np.float32, copy=False)
        self.pos += 1
        self.full = self.pos == self.rollout_steps

    def finish(self, last_values: np.ndarray, gamma: float, gae_lambda: float) -> None:
        if not self.full:
            raise RuntimeError("Cannot finish an incomplete rollout")
        self.advantages, self.returns = compute_gae(
            self.rewards,
            self.dones,
            self.values,
            last_values.astype(np.float32, copy=False),
            float(gamma),
            float(gae_lambda),
        )

    def as_tensors(self, device: torch.device) -> RolloutBatch:
        flat_obs = self.obs.reshape(self.rollout_steps * self.num_envs, *self.obs_shape)
        flat_actions = self.actions.reshape(self.rollout_steps * self.num_envs, self.action_dim)
        flat_log_probs = self.log_probs.reshape(-1)
        flat_advantages = self.advantages.reshape(-1)
        flat_returns = self.returns.reshape(-1)
        flat_values = self.values.reshape(-1)
        return RolloutBatch(
            obs=torch.as_tensor(flat_obs, dtype=torch.float32, device=device),
            actions=torch.as_tensor(flat_actions, dtype=torch.float32, device=device),
            old_log_probs=torch.as_tensor(flat_log_probs, dtype=torch.float32, device=device),
            advantages=torch.as_tensor(flat_advantages, dtype=torch.float32, device=device),
            returns=torch.as_tensor(flat_returns, dtype=torch.float32, device=device),
            old_values=torch.as_tensor(flat_values, dtype=torch.float32, device=device),
        )

    def summary(self) -> Dict[str, float]:
        return {
            "reward_mean": float(np.mean(self.rewards)),
            "advantage_mean": float(np.mean(self.advantages)),
            "return_mean": float(np.mean(self.returns)),
        }
