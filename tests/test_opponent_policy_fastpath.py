from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from wvs_ppo.selfplay.policies import CheckpointAgentCache, CheckpointPool, OpponentSelector, rule_action_batch


class _FakeCurrentAgent:
    def act_batch(self, obs_batch: np.ndarray, deterministic: bool = False):
        batch = int(obs_batch.shape[0])
        actions = np.full((batch, 2), 0.25, dtype=np.float32)
        logp = np.full(batch, 0.5, dtype=np.float32)
        values = np.full(batch, 1.5, dtype=np.float32)
        return actions, logp, values


class OpponentPolicyFastPathTests(unittest.TestCase):
    def test_rule_action_batch_matches_single_obs_batch_shape(self) -> None:
        obs = np.zeros((2, 10, 8), dtype=np.float32)
        obs[:, 1, 1:3] = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float32)
        obs[:, 3:7, 0] = 3.0
        obs[:, 3:7, 1:3] = np.array([1.0, 0.0], dtype=np.float32)
        obs[:, 3:7, 3] = 0.5
        obs[:, 3:7, 4] = 1.0

        actions = rule_action_batch(obs, "wolf", np.random.default_rng(1), noise=0.0)

        self.assertEqual(actions.shape, (2, 2))
        self.assertEqual(actions.dtype, np.float32)
        self.assertTrue(np.isfinite(actions).all())
        self.assertTrue((np.linalg.norm(actions, axis=1) <= 1.000001).all())

    def test_opponent_selector_rule_fast_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            selector = OpponentSelector(
                num_envs=3,
                rng=np.random.default_rng(2),
                checkpoint_pool=CheckpointPool(Path(tmp), max_size=2),
                checkpoint_cache=CheckpointAgentCache("cpu"),
                mix_ratios={},
                fixed_checkpoints={"wolf": None, "sheep": None},
                rule_noise=0.0,
                rule_avoidance_weight=1.0,
                rule_chase_weight=1.0,
            )
            obs = np.zeros((3, 10, 8), dtype=np.float32)
            obs[:, 1, 1] = 1.0

            actions, logp, values, counts, summary = selector.act("wolf", obs, _FakeCurrentAgent(), "rule")

        self.assertEqual(actions.shape, (3, 2))
        np.testing.assert_array_equal(logp, np.zeros(3, dtype=np.float32))
        np.testing.assert_array_equal(values, np.zeros(3, dtype=np.float32))
        self.assertEqual(counts, Counter({"rule": 3}))
        self.assertEqual(summary, "rule:3")

    def test_opponent_selector_current_fast_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            selector = OpponentSelector(
                num_envs=2,
                rng=np.random.default_rng(3),
                checkpoint_pool=CheckpointPool(Path(tmp), max_size=2),
                checkpoint_cache=CheckpointAgentCache("cpu"),
                mix_ratios={},
                fixed_checkpoints={"wolf": None, "sheep": None},
                rule_noise=0.0,
                rule_avoidance_weight=1.0,
                rule_chase_weight=1.0,
            )
            obs = np.zeros((2, 10, 8), dtype=np.float32)

            actions, logp, values, counts, summary = selector.act("sheep", obs, _FakeCurrentAgent(), "current")

        np.testing.assert_array_equal(actions, np.full((2, 2), 0.25, dtype=np.float32))
        np.testing.assert_array_equal(logp, np.full(2, 0.5, dtype=np.float32))
        np.testing.assert_array_equal(values, np.full(2, 1.5, dtype=np.float32))
        self.assertEqual(counts, Counter({"current": 2}))
        self.assertEqual(summary, "current:2")


if __name__ == "__main__":
    unittest.main()
