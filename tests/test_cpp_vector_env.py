from __future__ import annotations

import unittest
from dataclasses import asdict

import numpy as np

from wvs_ppo.config import EnvConfig, ObsConfig, RewardConfig
from wvs_ppo.native import _wvs_core, require_native_backend


FLOAT_STATS = {
    "distance",
    "wolf_wall_clearance",
    "sheep_wall_clearance",
    "wolf_crash_speed",
    "sheep_crash_speed",
    "episode_wolf_return",
    "episode_sheep_return",
    "episode_wolf_crash_speed",
    "episode_sheep_crash_speed",
}
INT_STATS = {"result_code", "step_count", "episode_length"}
BOOL_STATS = {
    "caught",
    "timeout",
    "done",
    "wolf_crashed",
    "sheep_crashed",
    "episode_wolf_crashed",
    "episode_sheep_crashed",
}
STATS_KEYS = FLOAT_STATS | INT_STATS | BOOL_STATS


class CppVectorEnvTests(unittest.TestCase):
    def setUp(self) -> None:
        if _wvs_core is None:
            self.skipTest("native extension is not built")
        self.backend = require_native_backend()

    def make_env(
        self,
        *,
        num_envs: int = 3,
        max_episode_steps: int = 8,
        auto_reset: bool = True,
    ):
        self.env_cfg = EnvConfig(max_episode_steps=max_episode_steps, obstacle_count=0)
        self.obs_cfg = ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2)
        self.reward_cfg = RewardConfig()
        return self.backend.BatchedWolfSheepEnv(
            num_envs=num_envs,
            env_config=asdict(self.env_cfg),
            obs_config=asdict(self.obs_cfg),
            reward_config=asdict(self.reward_cfg),
            seed=123,
            auto_reset=auto_reset,
            thread_count=1,
        )

    def test_reset_returns_batched_observation_array(self) -> None:
        env = self.make_env(num_envs=3)

        obs = env.reset(seed=456)

        self.assertEqual(obs.shape, (3, 2, self.obs_cfg.token_count, self.obs_cfg.token_feature_dim))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(np.isfinite(obs).all())

    def test_step_returns_batched_arrays_and_stats_schema(self) -> None:
        env = self.make_env(num_envs=3)
        env.reset()
        actions = np.zeros((3, 2, 2), dtype=np.float32)

        obs, rewards, terminated, truncated, stats = env.step(actions)

        self.assertEqual(obs.shape, (3, 2, self.obs_cfg.token_count, self.obs_cfg.token_feature_dim))
        self.assertEqual(obs.dtype, np.float32)
        self.assertEqual(rewards.shape, (3, 2))
        self.assertEqual(rewards.dtype, np.float32)
        self.assertEqual(terminated.shape, (3,))
        self.assertEqual(terminated.dtype, np.bool_)
        self.assertEqual(truncated.shape, (3,))
        self.assertEqual(truncated.dtype, np.bool_)
        self.assertEqual(set(stats), STATS_KEYS)
        for key in STATS_KEYS:
            self.assertEqual(stats[key].shape, (3,), key)
        for key in FLOAT_STATS:
            self.assertEqual(stats[key].dtype, np.float32, key)
        for key in INT_STATS:
            self.assertEqual(stats[key].dtype, np.int32, key)
        for key in BOOL_STATS:
            self.assertEqual(stats[key].dtype, np.bool_, key)
        np.testing.assert_array_equal(stats["step_count"], np.ones(3, dtype=np.int32))
        np.testing.assert_array_equal(stats["result_code"], np.zeros(3, dtype=np.int32))
        np.testing.assert_array_equal(stats["done"], np.zeros(3, dtype=np.bool_))

    def test_threaded_step_matches_single_thread_step(self) -> None:
        env_cfg = EnvConfig(max_episode_steps=5, obstacle_count=0, min_spawn_distance=10)
        obs_cfg = ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2)
        reward_cfg = RewardConfig()

        def make_env(thread_count: int):
            return self.backend.BatchedWolfSheepEnv(
                num_envs=4,
                env_config=asdict(env_cfg),
                obs_config=asdict(obs_cfg),
                reward_config=asdict(reward_cfg),
                seed=123,
                auto_reset=True,
                thread_count=thread_count,
            )

        single = make_env(1)
        threaded = make_env(2)
        np.testing.assert_allclose(single.reset(seed=999), threaded.reset(seed=999))
        actions = np.array(
            [
                [[0.1, 0.0], [0.0, -0.1]],
                [[0.3, 0.2], [-0.2, 0.1]],
                [[-0.4, 0.0], [0.2, 0.2]],
                [[0.0, -0.5], [0.1, 0.0]],
            ],
            dtype=np.float32,
        )

        for _ in range(3):
            single_result = single.step(actions)
            threaded_result = threaded.step(actions)
            np.testing.assert_allclose(single_result[0], threaded_result[0], rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(single_result[1], threaded_result[1], rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(single_result[2], threaded_result[2])
            np.testing.assert_array_equal(single_result[3], threaded_result[3])
            for key in single_result[4]:
                np.testing.assert_allclose(single_result[4][key], threaded_result[4][key], rtol=1e-6, atol=1e-6)

    def test_step_forcecasts_float64_actions(self) -> None:
        env = self.make_env(num_envs=2)
        env.reset()
        actions = np.zeros((2, 2, 2), dtype=np.float64)

        _, rewards, _, _, _ = env.step(actions)

        self.assertEqual(rewards.dtype, np.float32)

    def test_step_rejects_bad_action_shape(self) -> None:
        env = self.make_env(num_envs=3)
        env.reset()

        for bad_actions in (
            np.zeros((3, 2), dtype=np.float32),
            np.zeros((2, 2, 2), dtype=np.float32),
            np.zeros((3, 2, 3), dtype=np.float32),
        ):
            with self.subTest(shape=bad_actions.shape):
                with self.assertRaises(ValueError):
                    env.step(bad_actions)

    def test_unknown_config_keys_raise(self) -> None:
        env_config = asdict(EnvConfig())
        env_config["unexpected"] = 1

        with self.assertRaises(ValueError):
            self.backend.BatchedWolfSheepEnv(
                num_envs=1,
                env_config=env_config,
                obs_config=asdict(ObsConfig()),
                reward_config=asdict(RewardConfig()),
                seed=123,
                auto_reset=True,
                thread_count=1,
            )

    def test_auto_reset_false_blocks_after_timeout_until_reset(self) -> None:
        env = self.make_env(num_envs=2, max_episode_steps=1, auto_reset=False)
        env.reset()
        actions = np.zeros((2, 2, 2), dtype=np.float32)

        _, _, terminated, truncated, stats = env.step(actions)

        np.testing.assert_array_equal(terminated, np.zeros(2, dtype=np.bool_))
        np.testing.assert_array_equal(truncated, np.ones(2, dtype=np.bool_))
        np.testing.assert_array_equal(stats["done"], np.ones(2, dtype=np.bool_))
        np.testing.assert_array_equal(stats["episode_length"], np.ones(2, dtype=np.int32))
        with self.assertRaises(RuntimeError):
            env.step(actions)

        env.reset()
        env.step(actions)

    def test_manual_reset_layout_matches_config(self) -> None:
        env_cfg = EnvConfig(
            width=180,
            height=120,
            wolf_spawn=[30.0, 40.0],
            sheep_spawn={"x": 150.0, "y": 90.0},
            manual_obstacles=[{"x": 90.0, "y": 60.0, "radius": 12.0}, [50.0, 90.0, 6.0]],
            obstacle_count=2,
        )
        obs_cfg = ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2)
        env = self.backend.BatchedWolfSheepEnv(
            num_envs=1,
            env_config=asdict(env_cfg),
            obs_config=asdict(obs_cfg),
            reward_config=asdict(RewardConfig()),
            seed=123,
            auto_reset=True,
            thread_count=1,
        )

        env.reset(seed=456)
        state = env.get_state(0)

        np.testing.assert_allclose(state["wolf_pos"], [30.0, 40.0])
        np.testing.assert_allclose(state["sheep_pos"], [150.0, 90.0])
        self.assertEqual(len(state["obstacles"]), 2)
        self.assertEqual(state["obstacles"][0]["radius"], 12.0)
        self.assertEqual(state["obstacles"][1]["radius"], 6.0)

    def test_random_reset_layout_is_repeatable_and_legal(self) -> None:
        env_cfg = EnvConfig(
            width=120,
            height=120,
            obstacle_count=3,
            obstacle_radius_min=5.0,
            obstacle_radius_max=8.0,
            min_spawn_distance=25.0,
            spawn_margin=10.0,
        )
        obs_cfg = ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2)

        def make_env():
            return self.backend.BatchedWolfSheepEnv(
                num_envs=2,
                env_config=asdict(env_cfg),
                obs_config=asdict(obs_cfg),
                reward_config=asdict(RewardConfig()),
                seed=99,
                auto_reset=True,
                thread_count=1,
            )

        env_a = make_env()
        env_b = make_env()
        env_a.reset(seed=777)
        env_b.reset(seed=777)

        for env_idx in range(2):
            state_a = env_a.get_state(env_idx)
            state_b = env_b.get_state(env_idx)
            np.testing.assert_allclose(state_a["wolf_pos"], state_b["wolf_pos"])
            np.testing.assert_allclose(state_a["sheep_pos"], state_b["sheep_pos"])
            self.assertEqual(len(state_a["obstacles"]), int(env_cfg.obstacle_count))

            wolf = np.asarray(state_a["wolf_pos"], dtype=np.float32)
            sheep = np.asarray(state_a["sheep_pos"], dtype=np.float32)
            self.assertGreaterEqual(wolf[0], env_cfg.wolf_radius)
            self.assertLessEqual(wolf[0], env_cfg.width - env_cfg.wolf_radius)
            self.assertGreaterEqual(sheep[1], env_cfg.sheep_radius)
            self.assertLessEqual(sheep[1], env_cfg.height - env_cfg.sheep_radius)
            self.assertGreaterEqual(float(np.linalg.norm(wolf - sheep)), env_cfg.min_spawn_distance)
            for obstacle in state_a["obstacles"]:
                center = np.asarray([obstacle["x"], obstacle["y"]], dtype=np.float32)
                radius = float(obstacle["radius"])
                self.assertGreater(float(np.linalg.norm(center - wolf)), radius + env_cfg.wolf_radius + 20.0)
                self.assertGreater(float(np.linalg.norm(center - sheep)), radius + env_cfg.sheep_radius + 20.0)

    def test_auto_reset_advances_random_layout_repeatably(self) -> None:
        env_cfg = EnvConfig(
            width=120,
            height=120,
            max_episode_steps=1,
            obstacle_count=2,
            obstacle_radius_min=5.0,
            obstacle_radius_max=8.0,
            min_spawn_distance=25.0,
            spawn_margin=10.0,
        )
        obs_cfg = ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2)

        def make_env():
            return self.backend.BatchedWolfSheepEnv(
                num_envs=1,
                env_config=asdict(env_cfg),
                obs_config=asdict(obs_cfg),
                reward_config=asdict(RewardConfig()),
                seed=777,
                auto_reset=True,
                thread_count=1,
            )

        env_a = make_env()
        env_b = make_env()
        env_a.reset(seed=777)
        env_b.reset(seed=777)
        initial_state = env_a.get_state(0)
        actions = np.zeros((1, 2, 2), dtype=np.float32)

        env_a.step(actions)
        env_b.step(actions)
        next_state_a = env_a.get_state(0)
        next_state_b = env_b.get_state(0)

        np.testing.assert_allclose(next_state_a["wolf_pos"], next_state_b["wolf_pos"])
        np.testing.assert_allclose(next_state_a["sheep_pos"], next_state_b["sheep_pos"])
        self.assertNotEqual(
            tuple(np.asarray(initial_state["wolf_pos"], dtype=np.float32)),
            tuple(np.asarray(next_state_a["wolf_pos"], dtype=np.float32)),
        )


if __name__ == "__main__":
    unittest.main()
