from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wvs_ppo.config import TrainConfig
from wvs_ppo.runners.train import _training_context, build_arg_parser, build_configs_from_args, pack_action_batch, role_obs_batch
from wvs_ppo.selfplay.scheduler import RoleScheduler


class TrainCliTests(unittest.TestCase):
    def test_batched_role_obs_helper_selects_role_axis(self) -> None:
        observations = np.arange(2 * 2 * 3 * 4, dtype=np.float32).reshape(2, 2, 3, 4)

        np.testing.assert_array_equal(role_obs_batch(observations, "wolf"), observations[:, 0])
        np.testing.assert_array_equal(role_obs_batch(observations, "sheep"), observations[:, 1])

    def test_pack_action_batch_uses_native_role_order(self) -> None:
        wolf_actions = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        sheep_actions = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)

        packed = pack_action_batch(wolf_actions, sheep_actions)

        self.assertEqual(packed.shape, (2, 2, 2))
        self.assertEqual(packed.dtype, np.float32)
        np.testing.assert_array_equal(packed[:, 0], wolf_actions)
        np.testing.assert_array_equal(packed[:, 1], sheep_actions)

    def test_new_cli_flags_parse(self) -> None:
        args = build_arg_parser().parse_args(
            [
                "--updates",
                "3",
                "--env-width",
                "400",
                "--ray-count",
                "8",
                "--catch-reward",
                "20",
                "--sheep-wall-stick-penalty",
                "-0.03",
                "--wall-stick-penalty-range",
                "18",
                "--collision-bounce",
                "0.5",
                "--target-kl",
                "0.02",
                "--env-backend",
                "cpp",
                "--native-env-threads",
                "2",
            ]
        )
        self.assertEqual(args.updates, 3)
        self.assertEqual(args.env_width, 400)
        self.assertEqual(args.ray_count, 8)
        self.assertEqual(args.catch_reward, 20)
        self.assertEqual(args.sheep_wall_stick_penalty, -0.03)
        self.assertEqual(args.wall_stick_penalty_range, 18)
        self.assertEqual(args.collision_bounce, 0.5)
        self.assertEqual(args.target_kl, 0.02)
        self.assertEqual(args.env_backend, "cpp")
        self.assertEqual(args.native_env_threads, 2)

    def test_config_json_cli_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "TrainConfig": {"updates": 9, "rollout_steps": 64, "num_envs": 3},
                        "EnvConfig": {"width": 333},
                        "PPOConfig": {"minibatch_size": 16},
                    }
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "scripts/train_ppo.py",
                    "--config-json",
                    str(config_path),
                    "--dry-run-config",
                    "--updates",
                    "2",
                ],
                text=True,
                encoding="utf-8",
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
        data = json.loads(proc.stdout)
        self.assertEqual(data["TrainConfig"]["updates"], 2)
        self.assertEqual(data["TrainConfig"]["rollout_steps"], 64)
        self.assertEqual(data["EnvConfig"]["width"], 333)

    def test_negative_seed_generates_runtime_seed(self) -> None:
        args = build_arg_parser().parse_args(["--seed", "-1"])

        env_cfg, _obs_cfg, _reward_cfg, _model_cfg, _ppo_cfg, train_cfg, *_rest = build_configs_from_args(args)

        self.assertGreaterEqual(train_cfg.seed, 0)
        self.assertEqual(env_cfg.seed, train_cfg.seed)

    def test_curriculum_default_warmup_order_starts_with_wolf(self) -> None:
        cfg = TrainConfig(
            mode="curriculum",
            initial_training_role="wolf",
            warmup_wolf_updates=2,
            warmup_sheep_updates=3,
            switch_interval=2,
        )
        scheduler = RoleScheduler("alternate", cfg.switch_interval)

        self.assertEqual(_training_context(1, cfg, scheduler, "wolf"), ({"wolf"}, "warmup_wolf", "wolf"))
        self.assertEqual(_training_context(3, cfg, scheduler, "wolf"), ({"sheep"}, "warmup_sheep", "sheep"))
        self.assertEqual(_training_context(6, cfg, scheduler, "wolf"), ({"wolf"}, "selfplay", "wolf"))

    def test_curriculum_initial_sheep_warmup_order_starts_with_sheep(self) -> None:
        cfg = TrainConfig(
            mode="curriculum",
            initial_training_role="sheep",
            warmup_wolf_updates=2,
            warmup_sheep_updates=3,
            switch_interval=2,
        )
        scheduler = RoleScheduler("alternate", cfg.switch_interval)

        self.assertEqual(_training_context(1, cfg, scheduler, "wolf"), ({"sheep"}, "warmup_sheep", "sheep"))
        self.assertEqual(_training_context(4, cfg, scheduler, "wolf"), ({"wolf"}, "warmup_wolf", "wolf"))
        self.assertEqual(_training_context(6, cfg, scheduler, "wolf"), ({"sheep"}, "selfplay", "sheep"))


if __name__ == "__main__":
    unittest.main()
