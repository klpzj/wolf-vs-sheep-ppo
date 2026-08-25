from __future__ import annotations

import numpy as np


def compute_gae(
    rewards: np.ndarray,
    dones: np.ndarray,
    values: np.ndarray,
    last_values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    steps, num_envs = rewards.shape
    advantages = np.zeros((steps, num_envs), dtype=np.float32)
    last_gae = np.zeros(num_envs, dtype=np.float32)
    for step in reversed(range(steps)):
        if step == steps - 1:
            next_values = last_values
        else:
            next_values = values[step + 1]
        non_terminal = 1.0 - dones[step].astype(np.float32)
        delta = rewards[step] + gamma * next_values * non_terminal - values[step]
        last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
        advantages[step] = last_gae
    returns = advantages + values
    return advantages.astype(np.float32), returns.astype(np.float32)
