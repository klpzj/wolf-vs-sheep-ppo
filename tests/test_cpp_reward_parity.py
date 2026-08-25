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


class CppRewardParityTests(unittest.TestCase):
    def setUp(self) -> None:
        if _wvs_core is None:
            self.skipTest("native extension is not built")
        self.backend = require_native_backend()
        self.obs_cfg = ObsConfig(ray_count=16, fov_sector_count=3, fov_samples_per_sector=2, sensor_range=180.0)

    def base_env_cfg(self, **overrides: Any) -> EnvConfig:
        values = {
            "width": 100,
            "height": 100,
            "max_episode_steps": 50,
            "obstacle_count": 0,
            "min_spawn_distance": 10,
            **overrides,
        }
        return EnvConfig(**values)

    def assert_rewards_match(
        self,
        env_cfg: EnvConfig,
        reward_cfg: RewardConfig,
        state: dict[str, Any],
        wolf_action: Any,
        sheep_action: Any,
    ) -> None:
        py_env = WolfVsSheepPPOEnv(env_cfg, reward_cfg, self.obs_cfg, seed=7)
        py_env.reset(seed=7)
        _set_python_state(py_env, state)
        _py_obs, py_rewards, py_done, py_info = py_env.step({"wolf": wolf_action, "sheep": sheep_action})

        cpp_env = self.backend.BatchedWolfSheepEnv(
            num_envs=1,
            env_config=asdict(env_cfg),
            obs_config=asdict(self.obs_cfg),
            reward_config=asdict(reward_cfg),
            seed=7,
            auto_reset=False,
            thread_count=1,
        )
        cpp_env.reset(seed=7)
        cpp_env.set_state(0, state)
        _obs, cpp_rewards, terminated, truncated, stats = cpp_env.step(
            np.asarray([[[*wolf_action], [*sheep_action]]], dtype=np.float32)
        )

        np.testing.assert_allclose(cpp_rewards[0], [py_rewards["wolf"], py_rewards["sheep"]], rtol=1e-5, atol=1e-5)
        self.assertEqual(bool(terminated[0]), bool(py_info["caught"]))
        self.assertEqual(bool(truncated[0]), bool(py_info["timeout"]))
        self.assertEqual(bool(stats["done"][0]), bool(py_done))

    def test_distance_potential_rewards(self) -> None:
        self.assert_rewards_match(
            self.base_env_cfg(),
            RewardConfig(
                wolf_alive_penalty=0.0,
                sheep_alive_reward=0.0,
                wolf_near_distance_coef=0.0,
                sheep_near_danger_coef=0.0,
                sheep_clearance_coef=0.0,
                wolf_wall_stick_penalty=0.0,
                sheep_wall_stick_penalty=0.0,
            ),
            {
                "wolf_pos": [20.0, 50.0],
                "wolf_vel": [4.0, 0.0],
                "sheep_pos": [80.0, 50.0],
                "sheep_vel": [0.0, 0.0],
            },
            [0.0, 0.0],
            [0.0, 0.0],
        )

    def test_sheep_clearance_and_wall_stick_rewards(self) -> None:
        self.assert_rewards_match(
            self.base_env_cfg(natural_speed_decay=0.0),
            RewardConfig(
                wolf_alive_penalty=0.0,
                sheep_alive_reward=0.0,
                wolf_distance_coef=0.0,
                wolf_near_distance_coef=0.0,
                sheep_distance_coef=0.0,
                sheep_near_danger_coef=0.0,
                sheep_clearance_coef=3.0,
                wolf_wall_stick_penalty=-1.0,
                sheep_wall_stick_penalty=-2.0,
                wall_stick_penalty_range=12.0,
            ),
            {
                "wolf_pos": [6.0, 50.0],
                "wolf_vel": [0.0, 0.0],
                "sheep_pos": [80.0, 10.0],
                "sheep_vel": [0.0, 5.0],
            },
            [0.0, 0.0],
            [0.0, 0.0],
        )

    def test_crash_penalty_scaled_by_collision_speed(self) -> None:
        self.assert_rewards_match(
            self.base_env_cfg(),
            RewardConfig(
                wolf_alive_penalty=0.0,
                sheep_alive_reward=0.0,
                wolf_distance_coef=0.0,
                wolf_near_distance_coef=0.0,
                sheep_distance_coef=0.0,
                sheep_near_danger_coef=0.0,
                sheep_clearance_coef=0.0,
                wolf_wall_stick_penalty=0.0,
                sheep_wall_stick_penalty=0.0,
                wolf_crash_penalty=-2.0,
                sheep_crash_penalty=-3.0,
            ),
            {
                "wolf_pos": [45.0, 50.0],
                "wolf_vel": [5.0, 0.0],
                "sheep_pos": [85.0, 50.0],
                "sheep_vel": [0.0, 0.0],
                "obstacles": [{"x": 55.0, "y": 50.0, "radius": 5.0}],
            },
            [0.0, 0.0],
            [0.0, 0.0],
        )

    def test_caught_terminal_reward_precedes_timeout_reward(self) -> None:
        self.assert_rewards_match(
            self.base_env_cfg(max_episode_steps=1),
            RewardConfig(
                catch_reward=11.0,
                sheep_die_penalty=-12.0,
                escape_reward=99.0,
                wolf_timeout_penalty=-99.0,
                wolf_alive_penalty=0.0,
                sheep_alive_reward=0.0,
                wolf_distance_coef=0.0,
                wolf_near_distance_coef=0.0,
                sheep_distance_coef=0.0,
                sheep_near_danger_coef=0.0,
                sheep_clearance_coef=0.0,
                wolf_wall_stick_penalty=0.0,
                sheep_wall_stick_penalty=0.0,
            ),
            {
                "wolf_pos": [50.0, 50.0],
                "wolf_vel": [0.0, 0.0],
                "sheep_pos": [56.0, 50.0],
                "sheep_vel": [0.0, 0.0],
            },
            [0.0, 0.0],
            [0.0, 0.0],
        )

    def test_timeout_terminal_reward(self) -> None:
        self.assert_rewards_match(
            self.base_env_cfg(max_episode_steps=1),
            RewardConfig(
                catch_reward=11.0,
                sheep_die_penalty=-12.0,
                escape_reward=25.0,
                wolf_timeout_penalty=-8.0,
                wolf_alive_penalty=0.0,
                sheep_alive_reward=0.0,
                wolf_distance_coef=0.0,
                wolf_near_distance_coef=0.0,
                sheep_distance_coef=0.0,
                sheep_near_danger_coef=0.0,
                sheep_clearance_coef=0.0,
                wolf_wall_stick_penalty=0.0,
                sheep_wall_stick_penalty=0.0,
            ),
            {
                "wolf_pos": [20.0, 50.0],
                "wolf_vel": [0.0, 0.0],
                "sheep_pos": [80.0, 50.0],
                "sheep_vel": [0.0, 0.0],
            },
            [0.0, 0.0],
            [0.0, 0.0],
        )


if __name__ == "__main__":
    unittest.main()
