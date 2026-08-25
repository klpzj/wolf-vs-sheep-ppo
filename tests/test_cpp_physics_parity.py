from __future__ import annotations

import unittest
from dataclasses import asdict
from typing import Any

import numpy as np

from wvs_ppo.config import EnvConfig, ObsConfig, RewardConfig
from wvs_ppo.env import WolfVsSheepPPOEnv
from wvs_ppo.env.entities import Entity
from wvs_ppo.native import _wvs_core, require_native_backend


RESULT_CODES = {
    "running": 0,
    "caught": 1,
    "timeout": 2,
    "both_crashed": 3,
    "wolf_crashed": 4,
    "sheep_crashed": 5,
}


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


class CppPhysicsParityTests(unittest.TestCase):
    def setUp(self) -> None:
        if _wvs_core is None:
            self.skipTest("native extension is not built")
        self.backend = require_native_backend()
        self.obs_cfg = ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2)
        self.reward_cfg = RewardConfig()

    def run_transition(
        self,
        env_cfg: EnvConfig,
        state: dict[str, Any],
        wolf_action: Any,
        sheep_action: Any,
    ):
        py_env = WolfVsSheepPPOEnv(env_cfg, self.reward_cfg, self.obs_cfg, seed=7)
        py_env.reset(seed=7)
        _set_python_state(py_env, state)
        _py_obs, _py_rewards, py_done, py_info = py_env.step({"wolf": wolf_action, "sheep": sheep_action})

        cpp_env = self.backend.BatchedWolfSheepEnv(
            num_envs=1,
            env_config=asdict(env_cfg),
            obs_config=asdict(self.obs_cfg),
            reward_config=asdict(self.reward_cfg),
            seed=7,
            auto_reset=False,
            thread_count=1,
        )
        cpp_env.reset(seed=7)
        cpp_env.set_state(0, state)
        _obs, _rewards, terminated, truncated, stats = cpp_env.step(
            np.asarray([[[*wolf_action], [*sheep_action]]], dtype=np.float32)
        )
        cpp_state = cpp_env.get_state(0)
        return py_env, py_done, py_info, cpp_state, terminated, truncated, stats

    def assert_transition_matches(
        self,
        env_cfg: EnvConfig,
        state: dict[str, Any],
        wolf_action: Any,
        sheep_action: Any,
        *,
        atol: float = 1e-5,
    ) -> None:
        py_env, py_done, py_info, cpp_state, terminated, truncated, stats = self.run_transition(
            env_cfg,
            state,
            wolf_action,
            sheep_action,
        )
        assert py_env.world.wolf is not None
        assert py_env.world.sheep is not None

        np.testing.assert_allclose(cpp_state["wolf_pos"], py_env.world.wolf.pos, rtol=1e-6, atol=atol)
        np.testing.assert_allclose(cpp_state["wolf_vel"], py_env.world.wolf.vel, rtol=1e-6, atol=atol)
        np.testing.assert_allclose(cpp_state["sheep_pos"], py_env.world.sheep.pos, rtol=1e-6, atol=atol)
        np.testing.assert_allclose(cpp_state["sheep_vel"], py_env.world.sheep.vel, rtol=1e-6, atol=atol)
        self.assertEqual(cpp_state["step_count"], py_env.world.step_count)

        self.assertEqual(bool(terminated[0]), bool(py_info["caught"]))
        self.assertEqual(bool(truncated[0]), bool(py_info["timeout"]))
        self.assertEqual(bool(stats["done"][0]), bool(py_done))
        self.assertEqual(int(stats["result_code"][0]), RESULT_CODES[str(py_info["result"])])
        self.assertEqual(bool(stats["wolf_crashed"][0]), bool(py_info["wolf_crashed"]))
        self.assertEqual(bool(stats["sheep_crashed"][0]), bool(py_info["sheep_crashed"]))
        self.assertAlmostEqual(float(stats["wolf_crash_speed"][0]), float(py_info["wolf_crash_speed"]), places=5)
        self.assertAlmostEqual(float(stats["sheep_crash_speed"][0]), float(py_info["sheep_crash_speed"]), places=5)
        self.assertAlmostEqual(float(stats["distance"][0]), float(py_info["distance"]), places=5)
        self.assertAlmostEqual(float(stats["wolf_wall_clearance"][0]), float(py_info["wolf_wall_clearance"]), places=5)
        self.assertAlmostEqual(float(stats["sheep_wall_clearance"][0]), float(py_info["sheep_wall_clearance"]), places=5)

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

    def test_zero_action_decay(self) -> None:
        self.assert_transition_matches(
            self.base_env_cfg(),
            {
                "wolf_pos": [20.0, 50.0],
                "wolf_vel": [4.0, 0.0],
                "sheep_pos": [80.0, 50.0],
                "sheep_vel": [-2.0, 0.0],
            },
            [0.0, 0.0],
            [0.0, 0.0],
        )

    def test_action_clamp_unit_disk(self) -> None:
        self.assert_transition_matches(
            self.base_env_cfg(wolf_max_accel=1.0, sheep_max_accel=1.0),
            {
                "wolf_pos": [20.0, 50.0],
                "wolf_vel": [0.0, 0.0],
                "sheep_pos": [80.0, 50.0],
                "sheep_vel": [0.0, 0.0],
            },
            [3.0, 4.0],
            [0.0, 0.0],
        )

    def test_speed_cap(self) -> None:
        self.assert_transition_matches(
            self.base_env_cfg(wolf_max_speed=10.0),
            {
                "wolf_pos": [20.0, 50.0],
                "wolf_vel": [20.0, 0.0],
                "sheep_pos": [80.0, 50.0],
                "sheep_vel": [0.0, 0.0],
            },
            [1.0, 0.0],
            [0.0, 0.0],
        )

    def test_left_wall_collision(self) -> None:
        self.assert_transition_matches(
            self.base_env_cfg(),
            {
                "wolf_pos": [6.0, 50.0],
                "wolf_vel": [-5.0, 0.0],
                "sheep_pos": [80.0, 50.0],
                "sheep_vel": [0.0, 0.0],
            },
            [0.0, 0.0],
            [0.0, 0.0],
        )

    def test_obstacle_collision(self) -> None:
        self.assert_transition_matches(
            self.base_env_cfg(),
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

    def test_wall_bounce(self) -> None:
        self.assert_transition_matches(
            self.base_env_cfg(collision_bounce=1.0, natural_speed_decay=0.0),
            {
                "wolf_pos": [6.0, 50.0],
                "wolf_vel": [-5.0, 0.0],
                "sheep_pos": [80.0, 50.0],
                "sheep_vel": [0.0, 0.0],
            },
            [0.0, 0.0],
            [0.0, 0.0],
        )

    def test_obstacle_bounce(self) -> None:
        self.assert_transition_matches(
            self.base_env_cfg(collision_bounce=1.0, natural_speed_decay=0.0),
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

    def test_swept_collision(self) -> None:
        self.assert_transition_matches(
            self.base_env_cfg(wolf_radius=2.0, sheep_radius=2.0, natural_speed_decay=0.0, wolf_max_speed=100.0, sheep_max_speed=100.0),
            {
                "wolf_pos": [20.0, 48.5],
                "wolf_vel": [40.0, 0.0],
                "sheep_pos": [80.0, 51.5],
                "sheep_vel": [-40.0, 0.0],
            },
            [0.0, 0.0],
            [0.0, 0.0],
        )

    def test_no_false_swept_collision(self) -> None:
        self.assert_transition_matches(
            self.base_env_cfg(wolf_radius=2.0, sheep_radius=2.0, natural_speed_decay=0.0, wolf_max_speed=100.0, sheep_max_speed=100.0),
            {
                "wolf_pos": [20.0, 40.0],
                "wolf_vel": [40.0, 0.0],
                "sheep_pos": [80.0, 60.0],
                "sheep_vel": [-40.0, 0.0],
            },
            [0.0, 0.0],
            [0.0, 0.0],
        )


if __name__ == "__main__":
    unittest.main()
