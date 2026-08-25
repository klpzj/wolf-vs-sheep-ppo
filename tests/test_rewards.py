from __future__ import annotations

import unittest

import numpy as np

from wvs_ppo.config import EnvConfig, ObsConfig, RewardConfig
from wvs_ppo.env import WolfVsSheepPPOEnv
from wvs_ppo.env.entities import Entity
from wvs_ppo.env.physics import move_entity, resolve_circle_collision
from wvs_ppo.env.rewards import compute_rewards


class RewardTests(unittest.TestCase):
    def test_wall_stick_penalty_uses_boundary_clearance(self) -> None:
        cfg = RewardConfig(
            wolf_alive_penalty=0.0,
            sheep_alive_reward=0.0,
            wolf_distance_coef=0.0,
            wolf_near_distance_coef=0.0,
            sheep_distance_coef=0.0,
            sheep_near_danger_coef=0.0,
            sheep_clearance_coef=0.0,
            wolf_wall_stick_penalty=-1.0,
            sheep_wall_stick_penalty=-2.0,
            wall_stick_penalty_range=10.0,
            wall_stick_penalty_power=2.0,
        )
        rewards = compute_rewards(
            {
                "prev_norm_dist": 0.0,
                "next_norm_dist": 0.0,
                "catch_radius": 0.0,
                "next_wolf_wall_clearance": 0.0,
                "next_sheep_wall_clearance": 5.0,
            },
            cfg,
        )
        self.assertAlmostEqual(rewards["wolf"], -1.0)
        self.assertAlmostEqual(rewards["sheep"], -0.5)

    def test_env_reports_zero_clearance_when_agent_touches_wall(self) -> None:
        env_cfg = EnvConfig(
            width=100,
            height=100,
            min_spawn_distance=10,
            wolf_radius=5.0,
            sheep_radius=3.0,
            wolf_spawn=[5.0, 50.0],
            sheep_spawn=[60.0, 50.0],
        )
        env = WolfVsSheepPPOEnv(env_cfg, RewardConfig(), ObsConfig(), seed=3)
        env.reset(seed=3)
        self.assertAlmostEqual(env.world.wall_clearance("wolf"), 0.0)
        self.assertGreater(env.world.wall_clearance("sheep"), 0.0)
        _obs, _rewards, _done, info = env.step({"wolf": np.zeros(2), "sheep": np.zeros(2)})
        self.assertEqual(info["wolf_wall_clearance"], 0.0)

    def test_collision_bounce_zero_preserves_wall_clamp(self) -> None:
        entity = Entity.create(6.0, 50.0, 5.0, 100.0, (0, 0, 0), "agent")
        entity.vel = np.array([-5.0, 0.0], dtype=np.float32)
        crashed, crash_speed = move_entity(
            entity,
            np.zeros(2, dtype=np.float32),
            EnvConfig(width=100, height=100, natural_speed_decay=0.0, collision_bounce=0.0),
        )
        self.assertTrue(crashed)
        self.assertAlmostEqual(crash_speed, 5.0)
        np.testing.assert_allclose(entity.pos, np.array([5.0, 50.0], dtype=np.float32))
        np.testing.assert_allclose(entity.vel, np.array([0.0, 0.0], dtype=np.float32))

    def test_collision_bounce_reflects_wall_velocity_and_position(self) -> None:
        entity = Entity.create(6.0, 50.0, 5.0, 100.0, (0, 0, 0), "agent")
        entity.vel = np.array([-5.0, 0.0], dtype=np.float32)
        crashed, crash_speed = move_entity(
            entity,
            np.zeros(2, dtype=np.float32),
            EnvConfig(width=100, height=100, natural_speed_decay=0.0, collision_bounce=1.0),
        )
        self.assertTrue(crashed)
        self.assertAlmostEqual(crash_speed, 5.0)
        np.testing.assert_allclose(entity.pos, np.array([9.0, 50.0], dtype=np.float32))
        np.testing.assert_allclose(entity.vel, np.array([5.0, 0.0], dtype=np.float32))

    def test_collision_bounce_reflects_obstacle_radial_velocity(self) -> None:
        entity = Entity.create(45.0, 50.0, 5.0, 100.0, (0, 0, 0), "agent")
        obstacle = Entity.create(55.0, 50.0, 5.0, 0.0, (0, 0, 0), "obstacle")
        entity.vel = np.array([6.0, 0.0], dtype=np.float32)
        entity.pos = np.array([50.0, 50.0], dtype=np.float32)
        crashed, crash_speed = resolve_circle_collision(
            entity,
            obstacle,
            EnvConfig(collision_bounce=1.0),
        )
        self.assertTrue(crashed)
        self.assertAlmostEqual(crash_speed, 6.0)
        np.testing.assert_allclose(entity.pos, np.array([45.0, 50.0], dtype=np.float32))
        np.testing.assert_allclose(entity.vel, np.array([-6.0, 0.0], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
