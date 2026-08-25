from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from wvs_ppo.config import EnvConfig, ObsConfig, RewardConfig
from wvs_ppo.native import _wvs_core


class GymEnvTests(unittest.TestCase):
    def setUp(self) -> None:
        if importlib.util.find_spec("gymnasium") is None:
            self.skipTest("gymnasium is not installed")

    def test_python_gym_env_contract(self) -> None:
        from gymnasium.utils.env_checker import check_env

        from wvs_ppo.env.gym_env import WolfVsSheepGymEnv

        env = WolfVsSheepGymEnv(
            env_config=EnvConfig(max_episode_steps=3, obstacle_count=0, min_spawn_distance=10),
            reward_config=RewardConfig(),
            obs_config=ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2),
            role="wolf",
            opponent_source="zero",
            backend="python",
            seed=123,
        )
        check_env(env, skip_render_check=True)

    def test_registered_env_can_be_made(self) -> None:
        import gymnasium as gym

        from wvs_ppo.env.gym_env import register_gym_envs

        register_gym_envs()
        env = gym.make(
            "WolfVsSheepWolf-v0",
            env_config={"max_episode_steps": 3, "obstacle_count": 0, "min_spawn_distance": 10},
            obs_config={"ray_count": 4, "fov_sector_count": 3, "fov_samples_per_sector": 2},
            opponent_source="zero",
            backend="python",
            seed=123,
        )
        obs, info = env.reset(seed=123)
        self.assertEqual(obs.shape, (10, 8))
        self.assertTrue(np.isfinite(env.observation_space.low).all())
        self.assertTrue(np.isfinite(env.observation_space.high).all())
        next_obs, reward, terminated, truncated, step_info = env.step(np.zeros(2, dtype=np.float32))
        self.assertEqual(next_obs.shape, (10, 8))
        self.assertIsInstance(float(reward), float)
        self.assertIsInstance(bool(terminated), bool)
        self.assertIsInstance(bool(truncated), bool)
        self.assertEqual(step_info["role"], "wolf")
        env.close()

    def test_cpp_gym_env_smoke_when_native_is_available(self) -> None:
        if _wvs_core is None:
            self.skipTest("native extension is not built")
        from wvs_ppo.env.gym_env import WolfVsSheepGymEnv

        env = WolfVsSheepGymEnv(
            env_config=EnvConfig(max_episode_steps=3, obstacle_count=0, min_spawn_distance=10),
            reward_config=RewardConfig(),
            obs_config=ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2),
            role="sheep",
            opponent_source="zero",
            backend="cpp",
            seed=123,
        )
        obs, _ = env.reset(seed=123)
        next_obs, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
        self.assertTrue(env.observation_space.contains(obs))
        self.assertTrue(env.observation_space.contains(next_obs))
        self.assertEqual(info["role"], "sheep")
        self.assertIsInstance(float(reward), float)
        self.assertIsInstance(bool(terminated), bool)
        self.assertIsInstance(bool(truncated), bool)


if __name__ == "__main__":
    unittest.main()
