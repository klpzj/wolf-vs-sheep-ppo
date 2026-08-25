from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

import torch

from wvs_ppo.gui_qt.checkpoint_selection import find_latest_checkpoints
from wvs_ppo.gui_qt.checkpoint_inspector import inspect_checkpoint
from wvs_ppo.gui_qt.command_builder import build_train_command
from wvs_ppo.gui_qt.config_model import (
    config_from_values,
    default_values,
    load_gui_config,
    load_persistent_defaults,
    save_gui_config,
    save_persistent_defaults,
    validate_values,
)
from wvs_ppo.gui_qt.metrics_store import MetricsStore
from wvs_ppo.gui_qt.presets import REWARD_PRESETS, apply_preset
from wvs_ppo.gui_qt.run_store import RunStore
from wvs_ppo.runners.train import build_arg_parser


class GuiQtCoreTests(unittest.TestCase):
    def test_command_generation_and_validation(self) -> None:
        values = default_values()
        values.update(
            {
                "updates": 1,
                "rollout_steps": 32,
                "num_envs": 2,
                "ppo_epochs": 1,
                "minibatch_size": 16,
                "env_backend": "cpp",
                "native_env_threads": 2,
            }
        )
        command = build_train_command(values, project_root=".")
        self.assertNotIn("--use-latest-checkpoints", command)
        args = build_arg_parser().parse_args(command[3:])
        self.assertEqual(args.updates, 1)
        self.assertEqual(args.env_backend, "cpp")
        self.assertEqual(args.native_env_threads, 2)
        errors, _warnings = validate_values(values)
        self.assertEqual(errors, [])

    def test_gui_config_roundtrip_and_reward_preset(self) -> None:
        values = default_values()
        values.update({"env_backend": "native", "native_env_threads": 3, "use_latest_checkpoints": True})
        preset_name = list(REWARD_PRESETS.keys())[1]
        values = apply_preset(values, REWARD_PRESETS[preset_name])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gui_config.json"
            save_gui_config(path, config_from_values(values))
            loaded = load_gui_config(path)
        self.assertEqual(loaded.reward_cfg.catch_reward, 36.0)
        self.assertEqual(loaded.train_cfg.env_backend, "native")
        self.assertEqual(loaded.train_cfg.native_env_threads, 3)
        self.assertTrue(loaded.use_latest_checkpoints)

    def test_checkpoint_sidecar_config_loads_nested_configs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wolf_ppo_update_000001.json"
            path.write_text(
                json.dumps({"configs": {"RewardConfig": {"wolf_timeout_penalty": -22.0}, "TrainConfig": {"seed": 19}}}),
                encoding="utf-8",
            )
            loaded = load_gui_config(path)
        self.assertEqual(loaded.reward_cfg.wolf_timeout_penalty, -22.0)
        self.assertEqual(loaded.train_cfg.seed, 19)

    def test_generated_run_id_is_not_persisted_as_fixed_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            values = default_values()
            values["run_id"] = "20260624_221247_572800"
            save_persistent_defaults(values, root)

            raw = json.loads((root / "gui_defaults.json").read_text(encoding="utf-8"))
            self.assertEqual(raw["run_id"], "auto")
            loaded = load_persistent_defaults(root)
            self.assertEqual(loaded["run_id"], "auto")

    def test_manual_run_id_is_kept_in_persistent_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            values = default_values()
            values["run_id"] = "baseline_run"
            save_persistent_defaults(values, root)

            loaded = load_persistent_defaults(root)
            self.assertEqual(loaded["run_id"], "baseline_run")

    def test_metrics_store_incremental_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.csv"
            path.write_text("update,steps_per_sec,caught_rate_100\n1,10.5,0.2\n", encoding="utf-8")
            store = MetricsStore(path)
            self.assertEqual(store.refresh(), 1)
            with path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow([2, 11.5, 0.3])
            self.assertEqual(store.refresh(), 1)
            self.assertEqual(store.series("caught_rate_100")[1], [0.2, 0.3])

    def test_checkpoint_inspector_and_run_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "runs" / "run_a" / "checkpoints" / "wolf" / "wolf.pt"
            ckpt.parent.mkdir(parents=True)
            torch.save(
                {
                    "obs_shape": (35, 8),
                    "action_dim": 2,
                    "metadata": {"role": "wolf", "config_hash": "abc"},
                },
                ckpt,
            )
            report = inspect_checkpoint(ckpt, expected_role="wolf", expected_config_hash="different")
            self.assertTrue(report.compatible)
            self.assertEqual(report.warnings, ["config_hash differs from current config"])

            logs = root / "runs" / "run_a" / "logs"
            logs.mkdir()
            (logs / "train.csv").write_text("update,caught_rate_100,wolf_skipped_minibatches\n1,0.5,0\n", encoding="utf-8")
            (root / "runs" / "run_a" / "resolved_config.json").write_text(
                json.dumps(
                    {
                        "TrainConfig": {
                            "updates": 1,
                            "run_root": str(root / "runs"),
                            "run_id": "run_a",
                            "checkpoint_dir": str(root / "runs" / "run_a" / "checkpoints"),
                            "log_dir": str(root / "runs" / "run_a" / "logs"),
                        }
                    }
                ),
                encoding="utf-8",
            )
            store = RunStore(root / "runs")
            summary = store.scan()[0]
            self.assertEqual(summary.run_id, "run_a")
            self.assertEqual(summary.latest_checkpoints["wolf"], ckpt)
            loaded = store.load_config("run_a")
            self.assertEqual(loaded["TrainConfig"]["run_id"], "auto")
            self.assertEqual(loaded["TrainConfig"]["checkpoint_dir"], "checkpoints")

    def test_find_latest_checkpoints_by_role(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_wolf = root / "runs" / "run_a" / "checkpoints" / "wolf" / "wolf_ppo_update_000001.pt"
            new_wolf = root / "runs" / "run_b" / "checkpoints" / "wolf" / "wolf_ppo_update_000050.pt"
            sheep = root / "checkpoints" / "sheep" / "sheep_ppo_update_000020.pt"
            for idx, path in enumerate((old_wolf, new_wolf, sheep), start=1):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("checkpoint", encoding="utf-8")
                os.utime(path, (1000 + idx, 1000 + idx))

            latest = find_latest_checkpoints(default_values(), root)
            self.assertEqual(latest["wolf"], new_wolf)
            self.assertEqual(latest["sheep"], sheep)

    def test_use_latest_checkpoints_resolves_command_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wolf = root / "runs" / "run_a" / "checkpoints" / "wolf" / "wolf_ppo_update_000001.pt"
            sheep = root / "runs" / "run_a" / "checkpoints" / "sheep" / "sheep_ppo_update_000001.pt"
            for idx, path in enumerate((wolf, sheep), start=1):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("checkpoint", encoding="utf-8")
                os.utime(path, (2000 + idx, 2000 + idx))
            values = default_values()
            values["use_latest_checkpoints"] = True

            command = build_train_command(values, project_root=root)

        self.assertNotIn("--use-latest-checkpoints", command)
        self.assertEqual(command[command.index("--wolf") + 1], str(wolf))
        self.assertEqual(command[command.index("--sheep") + 1], str(sheep))

    def test_run_store_resets_generated_run_id_from_gui_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "20260624_221247_572800"
            run_dir.mkdir(parents=True)
            (run_dir / "gui_config.json").write_text(
                json.dumps({"TrainConfig": {"run_id": "20260624_221247_572800", "updates": 1}}),
                encoding="utf-8",
            )

            loaded = RunStore(root / "runs").load_config("20260624_221247_572800")
            self.assertEqual(loaded["TrainConfig"]["run_id"], "auto")


if __name__ == "__main__":
    unittest.main()
