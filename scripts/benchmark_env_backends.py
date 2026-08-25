from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


TIMING_COLUMNS = (
    "steps_per_sec",
    "rollout_steps_per_sec",
    "update_seconds",
    "rollout_seconds",
    "obs_prepare_seconds",
    "policy_seconds",
    "opponent_policy_seconds",
    "action_pack_seconds",
    "env_step_seconds",
    "buffer_add_seconds",
    "episode_stats_seconds",
    "post_rollout_value_seconds",
    "gae_seconds",
    "ppo_update_seconds",
)


def _float_value(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "") or 0.0)
    except ValueError:
        return 0.0


def _summarize_train_csv(path: Path, warmup_updates: int) -> dict[str, float]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"empty train log: {path}")
    used_rows = rows[min(max(0, int(warmup_updates)), max(0, len(rows) - 1)) :]
    summary: dict[str, float] = {"updates": float(len(rows)), "used_updates": float(len(used_rows))}
    for key in TIMING_COLUMNS:
        summary[key] = mean(_float_value(row, key) for row in used_rows)
    summary["policy_total_seconds"] = summary["policy_seconds"] + summary["opponent_policy_seconds"]
    summary["env_step_fraction"] = summary["env_step_seconds"] / max(1e-8, summary["update_seconds"])
    summary["policy_fraction"] = summary["policy_total_seconds"] / max(1e-8, summary["update_seconds"])
    summary["ppo_fraction"] = summary["ppo_update_seconds"] / max(1e-8, summary["update_seconds"])
    return summary


def _build_train_command(args: argparse.Namespace, backend: str, run_id: str) -> list[str]:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train_ppo.py"),
        "--updates",
        str(args.updates),
        "--rollout-steps",
        str(args.rollout_steps),
        "--num-envs",
        str(args.num_envs),
        "--env-workers",
        str(args.env_workers),
        "--env-backend",
        backend,
        "--native-env-threads",
        str(args.native_env_threads),
        "--device",
        args.device,
        "--mode",
        args.mode,
        "--wolf-opponent-source",
        args.wolf_opponent_source,
        "--sheep-opponent-source",
        args.sheep_opponent_source,
        "--ppo-epochs",
        str(args.ppo_epochs),
        "--minibatch-size",
        str(args.minibatch_size),
        "--run-root",
        str(args.run_root),
        "--run-id",
        run_id,
        "--save-interval",
        str(args.save_interval),
        "--log-interval",
        str(args.log_interval),
        "--seed",
        str(args.seed),
    ]
    if args.extra_train_arg:
        cmd.extend(args.extra_train_arg)
    return cmd


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark Python and C++ wolf-vs-sheep training environment backends.")
    parser.add_argument("--backends", nargs="+", choices=["python", "cpp", "native"], default=["python", "cpp"])
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--warmup-updates", type=int, default=1)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--env-workers", type=int, default=1)
    parser.add_argument("--native-env-threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mode", choices=["both", "alternate", "wolf", "sheep", "win_rate_switch", "curriculum"], default="wolf")
    parser.add_argument("--wolf-opponent-source", choices=["current", "rule", "random", "checkpoint", "pool", "mix"], default="current")
    parser.add_argument("--sheep-opponent-source", choices=["current", "rule", "random", "checkpoint", "pool", "mix"], default="rule")
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--run-root", default="/tmp/wvs_backend_benchmark")
    parser.add_argument("--run-prefix", default=None)
    parser.add_argument("--save-interval", type=int, default=999999)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--summary-csv", default=None)
    parser.add_argument("--extra-train-arg", action="append", default=[], help="Extra argument passed through to train_ppo.py. Repeat for each token.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_prefix = args.run_prefix or time.strftime("bench_%Y%m%d_%H%M%S")
    run_root = Path(args.run_root)
    summaries: list[dict[str, object]] = []

    for backend in args.backends:
        run_id = f"{run_prefix}_{backend}"
        cmd = _build_train_command(args, backend, run_id)
        print(f"running backend={backend} run_id={run_id}", flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
        train_csv = run_root / run_id / "logs" / "train.csv"
        summary = _summarize_train_csv(train_csv, args.warmup_updates)
        row: dict[str, object] = {"backend": backend, "run_id": run_id, "train_csv": str(train_csv)}
        row.update(summary)
        summaries.append(row)
        print(
            f"backend={backend} steps/s={summary['steps_per_sec']:.1f} "
            f"rollout_s={summary['rollout_seconds']:.4f} env_s={summary['env_step_seconds']:.4f} "
            f"obs_s={summary['obs_prepare_seconds']:.4f} pack_s={summary['action_pack_seconds']:.4f} "
            f"policy_s={summary['policy_total_seconds']:.4f} "
            f"env_frac={summary['env_step_fraction']:.2%} "
            f"ppo_s={summary['ppo_update_seconds']:.4f}",
            flush=True,
        )

    summary_csv = Path(args.summary_csv) if args.summary_csv else run_root / f"{run_prefix}_summary.csv"
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "backend",
        "run_id",
        "train_csv",
        "updates",
        "used_updates",
        *TIMING_COLUMNS,
        "policy_total_seconds",
        "env_step_fraction",
        "policy_fraction",
        "ppo_fraction",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)
    print(f"summary_csv={summary_csv}", flush=True)


if __name__ == "__main__":
    main()
