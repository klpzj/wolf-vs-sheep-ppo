from __future__ import annotations

import unittest

import numpy as np
import torch

from wvs_ppo.env.physics import action_to_accel
from wvs_ppo.rl.ppo import PPOAgent


class _FakeDistribution:
    @property
    def mode(self) -> torch.Tensor:
        return torch.tensor([[0.9, 0.9]], dtype=torch.float32)

    def sample(self) -> torch.Tensor:
        return torch.tensor([[0.9, 0.9]], dtype=torch.float32)

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return actions.sum(dim=-1)


class _FakeModel:
    def eval(self) -> None:
        return None

    def distribution(self, obs: torch.Tensor):
        return _FakeDistribution(), torch.zeros(obs.shape[0], dtype=torch.float32)


class PPOActionTests(unittest.TestCase):
    def test_act_batch_does_not_project_before_log_prob(self) -> None:
        agent = PPOAgent.__new__(PPOAgent)
        agent.device = torch.device("cpu")
        agent.model = _FakeModel()

        actions, log_probs, values = PPOAgent.act_batch(agent, np.zeros((1, 3, 8), dtype=np.float32))

        np.testing.assert_allclose(actions, np.array([[0.9, 0.9]], dtype=np.float32))
        np.testing.assert_allclose(log_probs, np.array([1.8], dtype=np.float32), rtol=1e-6)
        np.testing.assert_allclose(values, np.array([0.0], dtype=np.float32))

    def test_environment_still_projects_to_unit_acceleration_disk(self) -> None:
        accel = action_to_accel(np.array([0.9, 0.9], dtype=np.float32), max_accel=1.0)

        self.assertAlmostEqual(float(np.linalg.norm(accel)), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
