from __future__ import annotations

import csv
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from scripts.benchmark_env_backends import _build_train_command, _summarize_train_csv


class BenchmarkEnvBackendTests(unittest.TestCase):
    def test_build_train_command_sets_backend_and_run_id(self) -> None:
        args = Namespace(
            updates=2,
            rollout_steps=8,
            num_envs=3,
            env_workers=1,
            native_env_threads=1,
            device="cpu",
            mode="wolf",
            wolf_opponent_source="current",
            sheep_opponent_source="rule",
            ppo_epochs=1,
            minibatch_size=8,
            run_root="/tmp/bench",
            save_interval=999,
            log_interval=1,
            seed=123,
            extra_train_arg=["--ray-count", "4"],
        )

        cmd = _build_train_command(args, "cpp", "bench_cpp")

        self.assertIn("--env-backend", cmd)
        self.assertEqual(cmd[cmd.index("--env-backend") + 1], "cpp")
        self.assertEqual(cmd[cmd.index("--run-id") + 1], "bench_cpp")
        self.assertEqual(cmd[-2:], ["--ray-count", "4"])

    def test_summarize_train_csv_uses_warmup_cutoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["steps_per_sec", "update_seconds", "rollout_seconds", "env_step_seconds"],
                )
                writer.writeheader()
                writer.writerow({"steps_per_sec": "10", "update_seconds": "2", "rollout_seconds": "1", "env_step_seconds": "0.5"})
                writer.writerow({"steps_per_sec": "20", "update_seconds": "4", "rollout_seconds": "2", "env_step_seconds": "0.8"})
                writer.writerow({"steps_per_sec": "40", "update_seconds": "4", "rollout_seconds": "4", "env_step_seconds": "1.2"})

            summary = _summarize_train_csv(path, warmup_updates=1)

        self.assertEqual(summary["updates"], 3.0)
        self.assertEqual(summary["used_updates"], 2.0)
        self.assertEqual(summary["steps_per_sec"], 30.0)
        self.assertEqual(summary["rollout_seconds"], 3.0)
        self.assertEqual(summary["env_step_seconds"], 1.0)
        self.assertEqual(summary["policy_total_seconds"], 0.0)
        self.assertEqual(summary["env_step_fraction"], 0.25)


if __name__ == "__main__":
    unittest.main()
