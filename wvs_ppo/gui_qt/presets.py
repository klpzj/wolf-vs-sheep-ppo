from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from wvs_ppo.gui_qt.config_model import default_values


TRAINING_PRESETS: dict[str, dict[str, object]] = {
    "快速 smoke test": {
        "updates": 1,
        "rollout_steps": 32,
        "num_envs": 2,
        "env_workers": 1,
        "ppo_epochs": 1,
        "minibatch_size": 16,
        "save_interval": 1,
    },
    "CPU 调试": {
        "device": "cpu",
        "updates": 10,
        "rollout_steps": 64,
        "num_envs": 2,
        "env_workers": 1,
        "ppo_epochs": 2,
        "minibatch_size": 32,
    },
    "GPU 标准训练": {
        "device": "auto",
        "updates": 1000,
        "rollout_steps": 256,
        "num_envs": 8,
        "env_workers": 4,
        "mode": "alternate",
    },
    "课程学习": {
        "mode": "curriculum",
        "warmup_opponent_source": "rule",
        "warmup_wolf_updates": 100,
        "warmup_sheep_updates": 100,
        "wolf_opponent_source": "mix",
        "sheep_opponent_source": "mix",
    },
    "自博弈稳定训练": {
        "mode": "alternate",
        "wolf_opponent_source": "mix",
        "sheep_opponent_source": "mix",
        "mix_current_ratio": 0.50,
        "mix_pool_ratio": 0.20,
        "mix_rule_ratio": 0.20,
        "mix_random_ratio": 0.10,
        "target_kl": 0.03,
        "max_grad_norm": 0.25,
    },
    "固定 checkpoint 对战": {
        "wolf_opponent_source": "checkpoint",
        "sheep_opponent_source": "checkpoint",
        "mix_checkpoint_ratio": 1.0,
    },
}


REWARD_PRESETS: dict[str, dict[str, object]] = {
    "默认奖励": {},
    "更强狼": {
        "catch_reward": 36.0,
        "wolf_distance_coef": 20.0,
        "wolf_near_distance_coef": 16.0,
        "wolf_timeout_penalty": -12.0,
    },
    "更强羊": {
        "escape_reward": 36.0,
        "sheep_distance_coef": 10.0,
        "sheep_near_danger_coef": 14.0,
        "sheep_alive_reward": 0.06,
    },
    "更保守避障": {
        "wolf_crash_penalty": -2.0,
        "sheep_crash_penalty": -12.0,
        "sheep_clearance_coef": 3.0,
        "wolf_wall_stick_penalty": -0.01,
        "sheep_wall_stick_penalty": -0.04,
        "wall_stick_penalty_range": 16.0,
    },
}


def apply_preset(values: Mapping[str, object], preset: Mapping[str, object]) -> dict[str, object]:
    merged = dict(values)
    merged.update(preset)
    return merged


def preset_values(name: str) -> dict[str, object]:
    base = default_values()
    return apply_preset(base, TRAINING_PRESETS[name])


def save_user_preset(path: str | Path, values: Mapping[str, object]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(values), indent=2, sort_keys=True), encoding="utf-8")


def load_user_preset(path: str | Path) -> dict[str, object]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("preset JSON root must be an object")
    return dict(data)
