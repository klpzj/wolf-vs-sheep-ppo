from __future__ import annotations

import unittest
from dataclasses import asdict
from typing import Any

import numpy as np

from wvs_ppo.config import EnvConfig, ObsConfig, RewardConfig
from wvs_ppo.env import WolfVsSheepPPOEnv
from wvs_ppo.env.entities import Entity
from wvs_ppo.native import _wvs_core, require_native_backend


def _set_python_state(env: WolfVsSheepPPOEnv, state: dict[str, Any]) -> None:
    assert env.world.wolf is not None
    assert env.world.sheep is not None
    env.world.wolf.pos = np.asarray(state["wolf_pos"], dtype=np.float32)
    env.world.wolf.vel = np.asarray(state["wolf_vel"], dtype=np.float32)
    env.world.sheep.pos = np.asarray(state["sheep_pos"], dtype=np.float32)
    env.world.sheep.vel = np.asarray(state["sheep_vel"], dtype=np.float32)
    env.world.step_count = int(state.get("step_count", 0))
    env.world.obstacles = [
        Entity.create(
            float(obstacle["x"]),
            float(obstacle["y"]),
            float(obstacle["radius"]),
            0.0,
            (135, 135, 135),
            f"obstacle_{idx}",
        )
        for idx, obstacle in enumerate(state.get("obstacles", []))
    ]


class CppObservationParityTests(unittest.TestCase):
    def setUp(self) -> None:
        if _wvs_core is None:
            self.skipTest("native extension is not built")
        self.backend = require_native_backend()
        self.reward_cfg = RewardConfig()

    def assert_observations_match(
        self,
        env_cfg: EnvConfig,
        obs_cfg: ObsConfig,
        state: dict[str, Any],
        wolf_action: Any,
        sheep_action: Any,
    ) -> None:
        py_env = WolfVsSheepPPOEnv(env_cfg, self.reward_cfg, obs_cfg, seed=7)
        py_env.reset(seed=7)
        _set_python_state(py_env, state)
        py_obs, _py_rewards, _py_done, _py_info = py_env.step({"wolf": wolf_action, "sheep": sheep_action})
        py_batched = np.stack([py_obs["wolf"], py_obs["sheep"]], axis=0)

        cpp_env = self.backend.BatchedWolfSheepEnv(
            num_envs=1,
            env_config=asdict(env_cfg),
            obs_config=asdict(obs_cfg),
            reward_config=asdict(self.reward_cfg),
            seed=7,
            auto_reset=False,
            thread_count=1,
        )
        cpp_env.reset(seed=7)
        cpp_env.set_state(0, state)
        cpp_obs, _cpp_rewards, _terminated, _truncated, _stats = cpp_env.step(
            np.asarray([[[*wolf_action], [*sheep_action]]], dtype=np.float32)
        )

        self.assertEqual(cpp_obs.shape, (1, 2, obs_cfg.token_count, obs_cfg.token_feature_dim))
        self.assertEqual(cpp_obs.dtype, np.float32)
        np.testing.assert_allclose(cpp_obs[0], py_batched, rtol=1e-5, atol=1e-5)

    def test_small_schema_token_types_and_features(self) -> None:
        obs_cfg = ObsConfig(ray_count=4, fov_sector_count=4, fov_samples_per_sector=3)
        env_cfg = EnvConfig(width=100, height=100, max_episode_steps=500, obstacle_count=0, min_spawn_distance=10)
        state = {
            "wolf_pos": [25.0, 50.0],
            "wolf_vel": [3.0, -1.0],
            "sheep_pos": [72.0, 54.0],
            "sheep_vel": [-2.0, 1.5],
            "step_count": 249,
            "obstacles": [{"x": 50.0, "y": 50.0, "radius": 5.0}],
        }

        self.assert_observations_match(env_cfg, obs_cfg, state, [0.9, 0.9], [-0.5, 0.25])

    def test_boundary_rays_from_center(self) -> None:
        obs_cfg = ObsConfig(ray_count=4, fov_sector_count=2, fov_samples_per_sector=2)
        env_cfg = EnvConfig(width=100, height=100, max_episode_steps=100, obstacle_count=0, min_spawn_distance=10)
        state = {
            "wolf_pos": [50.0, 50.0],
            "wolf_vel": [0.0, 0.0],
            "sheep_pos": [80.0, 70.0],
            "sheep_vel": [0.0, 0.0],
        }

        self.assert_observations_match(env_cfg, obs_cfg, state, [0.0, 0.0], [0.0, 0.0])

    def test_full_default_schema_with_obstacle(self) -> None:
        obs_cfg = ObsConfig()
        env_cfg = EnvConfig(width=140, height=110, max_episode_steps=400, obstacle_count=0, min_spawn_distance=10)
        state = {
            "wolf_pos": [30.0, 40.0],
            "wolf_vel": [2.0, 1.0],
            "sheep_pos": [100.0, 70.0],
            "sheep_vel": [-1.0, 2.0],
            "step_count": 123,
            "obstacles": [{"x": 65.0, "y": 52.0, "radius": 9.0}],
        }

        self.assert_observations_match(env_cfg, obs_cfg, state, [0.25, -0.75], [-0.4, 0.3])


if __name__ == "__main__":
    unittest.main()
