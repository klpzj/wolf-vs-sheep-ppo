from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wvs_ppo.config import EnvConfig, ObsConfig, RewardConfig
from wvs_ppo.env import WolfVsSheepPPOEnv
from wvs_ppo.gui_qt.command_builder import build_game_command
from wvs_ppo.gui_qt.config_model import default_values
from wvs_ppo.runners.play import build_arg_parser, build_env_config_from_args, build_reward_config_from_args


class ManualMapTests(unittest.TestCase):
    def test_map_json_controls_spawns_and_obstacles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            map_path = Path(tmp) / "map.json"
            map_path.write_text(
                json.dumps(
                    {
                        "width": 180,
                        "height": 120,
                        "wolf_spawn": [30, 40],
                        "sheep_spawn": {"x": 150, "y": 90},
                        "obstacles": [{"x": 90, "y": 60, "radius": 12}, [50, 90, 6]],
                    }
                ),
                encoding="utf-8",
            )
            args = build_arg_parser().parse_args(["--map-json", str(map_path), "--seed", "7"])
            env_cfg = build_env_config_from_args(args)

        env = WolfVsSheepPPOEnv(env_cfg, RewardConfig(), ObsConfig(), seed=7)
        env.reset(seed=7)
        self.assertEqual(env_cfg.width, 180)
        self.assertEqual(env_cfg.height, 120)
        np.testing.assert_allclose(env.world.wolf.pos, np.asarray([30, 40], dtype=np.float32))
        np.testing.assert_allclose(env.world.sheep.pos, np.asarray([150, 90], dtype=np.float32))
        self.assertEqual(len(env.world.obstacles), 2)
        self.assertEqual(env.world.obstacles[0].radius, 12)
        self.assertEqual(env.world.obstacles[1].radius, 6)

    def test_play_cli_accepts_manual_map_values(self) -> None:
        args = build_arg_parser().parse_args(
            [
                "--env-width",
                "160",
                "--env-height",
                "110",
                "--wolf-spawn",
                "20,30",
                "--sheep-spawn",
                "140,90",
                "--manual-obstacle",
                "70,50,8",
                "--collision-bounce",
                "0.25",
            ]
        )
        env_cfg = build_env_config_from_args(args)
        self.assertEqual(env_cfg.width, 160)
        self.assertEqual(env_cfg.height, 110)
        self.assertEqual(env_cfg.wolf_spawn, [20.0, 30.0])
        self.assertEqual(env_cfg.sheep_spawn, [140.0, 90.0])
        self.assertEqual(env_cfg.manual_obstacles, [{"x": 70.0, "y": 50.0, "radius": 8.0}])
        self.assertEqual(env_cfg.obstacle_count, 1)
        self.assertEqual(env_cfg.collision_bounce, 0.25)

    def test_play_cli_accepts_near_range_reward_values(self) -> None:
        args = build_arg_parser().parse_args(
            [
                "--wolf-near-distance-range",
                "75",
                "--sheep-near-danger-range",
                "90",
                "--wolf-wall-stick-penalty",
                "-0.02",
                "--sheep-wall-stick-penalty",
                "-0.05",
                "--wall-stick-penalty-range",
                "14",
            ]
        )
        reward_cfg = build_reward_config_from_args(args)
        self.assertEqual(reward_cfg.wolf_near_distance_range, 75.0)
        self.assertEqual(reward_cfg.sheep_near_danger_range, 90.0)
        self.assertEqual(reward_cfg.wolf_wall_stick_penalty, -0.02)
        self.assertEqual(reward_cfg.sheep_wall_stick_penalty, -0.05)
        self.assertEqual(reward_cfg.wall_stick_penalty_range, 14.0)

    def test_play_config_json_dry_run_preserves_game_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "game_config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "EnvConfig": {"width": 177, "max_episode_steps": 3},
                        "ObsConfig": {"ray_count": 8, "fov_sector_count": 7},
                        "RewardConfig": {"wolf_timeout_penalty": -77.0},
                        "TrainConfig": {"seed": 123, "device": "cpu"},
                    }
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "scripts/play_game.py",
                    "--config-json",
                    str(config_path),
                    "--dry-run-config",
                ],
                text=True,
                encoding="utf-8",
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
        data = json.loads(proc.stdout)
        self.assertEqual(data["TrainConfig"]["seed"], 123)
        self.assertEqual(data["EnvConfig"]["seed"], 123)
        self.assertEqual(data["EnvConfig"]["width"], 177)
        self.assertEqual(data["ObsConfig"]["ray_count"], 8)
        self.assertEqual(data["ObsConfig"]["token_count"], 18)
        self.assertEqual(data["RewardConfig"]["wolf_timeout_penalty"], -77.0)

    def test_game_command_includes_reward_timeout_penalty(self) -> None:
        values = default_values()
        values["wolf_timeout_penalty"] = -55.0
        command = build_game_command(values, {"mode": "ai-vs-ai"}, project_root=".")
        args = build_arg_parser().parse_args(command[2:])
        self.assertEqual(args.wolf_timeout_penalty, -55.0)

    def test_game_command_map_json_does_not_override_layout(self) -> None:
        values = default_values()
        command = build_game_command(values, {"mode": "ai-vs-ai", "map_json": "maps/example_manual_map.json"}, project_root=".")
        self.assertNotIn("--env-width", command)
        self.assertNotIn("--env-height", command)
        self.assertNotIn("--obstacles", command)
        self.assertIn("--max-episode-steps", command)

    def test_random_spawns_avoid_fixed_obstacles(self) -> None:
        env_cfg = EnvConfig(
            width=120,
            height=120,
            min_spawn_distance=10,
            spawn_margin=8,
            manual_obstacles=[{"x": 60, "y": 60, "radius": 20}],
        )
        env = WolfVsSheepPPOEnv(env_cfg, RewardConfig(), ObsConfig(), seed=11)
        for seed in range(10):
            env.reset(seed=seed)
            obstacle = env.world.obstacles[0]
            self.assertGreater(float(np.linalg.norm(env.world.wolf.pos - obstacle.pos)), env.world.wolf.radius + obstacle.radius)
            self.assertGreater(float(np.linalg.norm(env.world.sheep.pos - obstacle.pos)), env.world.sheep.radius + obstacle.radius)


if __name__ == "__main__":
    unittest.main()
