from __future__ import annotations

import argparse
from typing import Iterable

import numpy as np

from wvs_ppo.config import EnvConfig, ObsConfig, RewardConfig
from wvs_ppo.env import WolfVsSheepPPOEnv
from wvs_ppo.rl import PPOAgent
from wvs_ppo.selfplay import random_action_batch, rule_action_batch


def random_action(rng: np.random.Generator) -> np.ndarray:
    return random_action_batch(1, rng)[0]


def _act(source: str, role: str, obs, agent: PPOAgent | None, rng: np.random.Generator) -> np.ndarray:
    if source == "checkpoint" and agent is not None:
        action, _, _ = agent.act(obs, deterministic=True)
        return action
    if source == "rule":
        return rule_action_batch(obs[None, ...], role, rng, noise=0.0)[0]
    return random_action(rng)


def evaluate(
    wolf_path: str | None,
    sheep_path: str | None,
    episodes: int,
    seed: int,
    max_steps: int,
    wolf_source: str,
    sheep_source: str,
) -> dict[str, float]:
    env_cfg = EnvConfig(seed=seed, max_episode_steps=max_steps)
    env = WolfVsSheepPPOEnv(env_cfg, RewardConfig(), ObsConfig(), seed=seed)
    wolf_agent = PPOAgent.from_checkpoint(wolf_path, load_optimizer=False) if wolf_path and wolf_source == "checkpoint" else None
    sheep_agent = PPOAgent.from_checkpoint(sheep_path, load_optimizer=False) if sheep_path and sheep_source == "checkpoint" else None
    rng = np.random.default_rng(seed)

    counts = {"caught": 0, "timeout": 0, "other": 0}
    lengths = []
    wolf_returns = []
    sheep_returns = []
    for ep in range(int(episodes)):
        obs = env.reset(seed=seed + ep * 17)
        done = False
        total_wolf = 0.0
        total_sheep = 0.0
        last_info = {"result": "unknown", "step_count": 0}
        while not done:
            wolf_action = _act(wolf_source, "wolf", obs["wolf"], wolf_agent, rng)
            sheep_action = _act(sheep_source, "sheep", obs["sheep"], sheep_agent, rng)
            obs, rewards, done, last_info = env.step({"wolf": wolf_action, "sheep": sheep_action})
            total_wolf += rewards["wolf"]
            total_sheep += rewards["sheep"]
        result = str(last_info.get("result", "other"))
        if result not in counts:
            result = "other"
        counts[result] += 1
        lengths.append(int(last_info.get("step_count", 0)))
        wolf_returns.append(total_wolf)
        sheep_returns.append(total_sheep)

    total = max(1, int(episodes))
    return {
        "episodes": float(total),
        "caught_rate": counts["caught"] / total,
        "timeout_rate": counts["timeout"] / total,
        "other_rate": counts["other"] / total,
        "length_mean": float(np.mean(lengths)) if lengths else 0.0,
        "wolf_return_mean": float(np.mean(wolf_returns)) if wolf_returns else 0.0,
        "sheep_return_mean": float(np.mean(sheep_returns)) if sheep_returns else 0.0,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Wolf vs Sheep PPO agents")
    parser.add_argument("--wolf", default=None, help="Wolf checkpoint. Omit for random wolf.")
    parser.add_argument("--sheep", default=None, help="Sheep checkpoint. Omit for random sheep.")
    parser.add_argument("--wolf-source", choices=["checkpoint", "rule", "random"], default="checkpoint")
    parser.add_argument("--sheep-source", choices=["checkpoint", "rule", "random"], default="checkpoint")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--max-steps", type=int, default=500)
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    metrics = evaluate(args.wolf, args.sheep, args.episodes, args.seed, args.max_steps, args.wolf_source, args.sheep_source)
    for key, value in metrics.items():
        if key == "episodes":
            print(f"{key}: {int(value)}")
        else:
            print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
