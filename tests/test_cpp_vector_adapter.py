from __future__ import annotations

import unittest

import numpy as np

from wvs_ppo.config import EnvConfig, ObsConfig, RewardConfig
from wvs_ppo.env.vector_env import make_vector_env
from wvs_ppo.native import _wvs_core


class CppVectorAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        if _wvs_core is None:
            self.skipTest("native extension is not built")

    def test_cpp_backend_matches_training_vector_contract(self) -> None:
        env_cfg = EnvConfig(max_episode_steps=2, obstacle_count=0, min_spawn_distance=10)
        obs_cfg = ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2)
        reward_cfg = RewardConfig()
        vec_env = make_vector_env(
            3,
            1,
            env_cfg,
            reward_cfg,
            obs_cfg,
            123,
            backend="cpp",
            native_env_threads=1,
        )

        obs = vec_env.reset()
        self.assertEqual(len(obs), 3)
        self.assertEqual(obs[0]["wolf"].shape, (obs_cfg.token_count, obs_cfg.token_feature_dim))
        actions = [{"wolf": np.zeros(2, dtype=np.float32), "sheep": np.zeros(2, dtype=np.float32)} for _ in range(3)]

        next_obs, rewards, dones, infos = vec_env.step(actions)

        self.assertEqual(len(next_obs), 3)
        self.assertEqual(rewards["wolf"].shape, (3,))
        self.assertEqual(rewards["sheep"].dtype, np.float32)
        self.assertEqual(dones.shape, (3,))
        self.assertEqual(dones.dtype, np.bool_)
        self.assertEqual(len(infos), 3)
        self.assertIn("result", infos[0])
        self.assertIn("distance", infos[0])

    def test_cpp_backend_exposes_raw_batched_rollout_contract(self) -> None:
        env_cfg = EnvConfig(max_episode_steps=2, obstacle_count=0, min_spawn_distance=10)
        obs_cfg = ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2)
        reward_cfg = RewardConfig()
        vec_env = make_vector_env(
            3,
            1,
            env_cfg,
            reward_cfg,
            obs_cfg,
            123,
            backend="cpp",
            native_env_threads=1,
        )

        obs = vec_env.reset_batched()
        self.assertTrue(vec_env.supports_batched_rollout)
        self.assertEqual(obs.shape, (3, 2, obs_cfg.token_count, obs_cfg.token_feature_dim))
        self.assertEqual(obs.dtype, np.float32)
        actions = np.zeros((3, 2, 2), dtype=np.float32)

        next_obs, rewards, dones, stats = vec_env.step_batched(actions)

        self.assertEqual(next_obs.shape, (3, 2, obs_cfg.token_count, obs_cfg.token_feature_dim))
        self.assertEqual(next_obs.dtype, np.float32)
        self.assertEqual(rewards.shape, (3, 2))
        self.assertEqual(rewards.dtype, np.float32)
        self.assertEqual(dones.shape, (3,))
        self.assertEqual(dones.dtype, np.bool_)
        self.assertEqual(stats["result_code"].shape, (3,))
        self.assertEqual(stats["episode_wolf_return"].dtype, np.float32)

    def test_cpp_backend_rejects_bad_raw_action_shape(self) -> None:
        vec_env = make_vector_env(
            2,
            1,
            EnvConfig(max_episode_steps=2, obstacle_count=0, min_spawn_distance=10),
            RewardConfig(),
            ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2),
            123,
            backend="cpp",
            native_env_threads=1,
        )
        vec_env.reset_batched()

        with self.assertRaises(ValueError):
            vec_env.step_batched(np.zeros((2, 2), dtype=np.float32))

    def test_cpp_batched_step_can_return_raw_observation_view(self) -> None:
        vec_env = make_vector_env(
            1,
            1,
            EnvConfig(max_episode_steps=4, obstacle_count=0, min_spawn_distance=10),
            RewardConfig(),
            ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2),
            123,
            backend="cpp",
            native_env_threads=1,
        )
        vec_env.reset_batched()
        actions = np.zeros((1, 2, 2), dtype=np.float32)

        copied_obs, _, _, _ = vec_env.step_batched(actions)
        raw_obs, _, _, _ = vec_env.step_batched(actions, copy_observation=False)

        self.assertIsNone(copied_obs.base)
        self.assertIsNotNone(raw_obs.base)

    def test_unknown_backend_raises(self) -> None:
        with self.assertRaises(ValueError):
            make_vector_env(1, 1, EnvConfig(), RewardConfig(), ObsConfig(), 1, backend="bad")


if __name__ == "__main__":
    unittest.main()
