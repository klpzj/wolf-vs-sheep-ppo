from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Set

import numpy as np
import torch

from wvs_ppo.config import (
    EnvConfig,
    ModelConfig,
    ObsConfig,
    PPOConfig,
    RewardConfig,
    TrainConfig,
    config_to_dict,
    dataclass_from_dict,
)
from wvs_ppo.env.vector_env import make_vector_env, resolve_env_workers, result_name
from wvs_ppo.rl import PPOAgent, VectorRolloutBuffer
from wvs_ppo.run_ids import is_auto_run_id, make_run_id
from wvs_ppo.selfplay import CheckpointAgentCache, CheckpointPool, OpponentSelector, RoleScheduler
from wvs_ppo.types import ACTION_DIM, Role


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stack_obs(obs_list: List[Dict[Role, np.ndarray]], role: Role) -> np.ndarray:
    return np.stack([obs[role] for obs in obs_list], axis=0).astype(np.float32, copy=False)


ROLE_INDEX: Dict[Role, int] = {"wolf": 0, "sheep": 1}


def role_obs_batch(observations: object, role: Role) -> np.ndarray:
    if isinstance(observations, np.ndarray):
        return np.asarray(observations[:, ROLE_INDEX[role]], dtype=np.float32)
    return stack_obs(observations, role)


def pack_action_batch(wolf_actions: np.ndarray, sheep_actions: np.ndarray) -> np.ndarray:
    action_batch = np.empty((wolf_actions.shape[0], 2, ACTION_DIM), dtype=np.float32)
    action_batch[:, ROLE_INDEX["wolf"], :] = wolf_actions.astype(np.float32, copy=False)
    action_batch[:, ROLE_INDEX["sheep"], :] = sheep_actions.astype(np.float32, copy=False)
    return action_batch


def prepare_run_paths(train_cfg: TrainConfig) -> None:
    if not bool(train_cfg.use_run_dir):
        if is_auto_run_id(train_cfg.run_id):
            train_cfg.run_id = ""
        return

    run_id = str(train_cfg.run_id).strip()
    if is_auto_run_id(run_id):
        run_id = make_run_id()
    train_cfg.run_id = run_id

    run_root = Path(train_cfg.run_root)
    checkpoint_dir = Path(train_cfg.checkpoint_dir)
    log_dir = Path(train_cfg.log_dir)
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = run_root / run_id / checkpoint_dir
    if not log_dir.is_absolute():
        log_dir = run_root / run_id / log_dir
    train_cfg.checkpoint_dir = str(checkpoint_dir)
    train_cfg.log_dir = str(log_dir)


def training_config_hash(
    env_cfg: EnvConfig,
    obs_cfg: ObsConfig,
    reward_cfg: RewardConfig,
    model_cfg: ModelConfig,
    ppo_cfg: PPOConfig,
) -> str:
    data = config_to_dict(env_cfg, obs_cfg, reward_cfg, model_cfg, ppo_cfg)
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def effective_config_dict(
    env_cfg: EnvConfig,
    obs_cfg: ObsConfig,
    reward_cfg: RewardConfig,
    model_cfg: ModelConfig,
    ppo_cfg: PPOConfig,
    train_cfg: TrainConfig,
    wolf_checkpoint: str | None = None,
    sheep_checkpoint: str | None = None,
    stop_file: str | None = None,
) -> Dict[str, Any]:
    data = config_to_dict(env_cfg, obs_cfg, reward_cfg, model_cfg, ppo_cfg, train_cfg)
    data["Checkpoints"] = {
        "wolf": wolf_checkpoint or "",
        "sheep": sheep_checkpoint or "",
    }
    if stop_file:
        data["Runtime"] = {"stop_file": stop_file}
    return data


def _run_output_dir(train_cfg: TrainConfig) -> Path:
    if train_cfg.use_run_dir and str(train_cfg.run_id).strip():
        return Path(train_cfg.run_root) / str(train_cfg.run_id)
    return Path(train_cfg.log_dir)


def write_effective_config(path: str | Path, data: Mapping[str, Any]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return output


def write_resolved_config(
    env_cfg: EnvConfig,
    obs_cfg: ObsConfig,
    reward_cfg: RewardConfig,
    model_cfg: ModelConfig,
    ppo_cfg: PPOConfig,
    train_cfg: TrainConfig,
    wolf_checkpoint: str | None = None,
    sheep_checkpoint: str | None = None,
    stop_file: str | None = None,
) -> Path:
    output_dir = _run_output_dir(train_cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    return write_effective_config(
        output_dir / "resolved_config.json",
        effective_config_dict(
            env_cfg,
            obs_cfg,
            reward_cfg,
            model_cfg,
            ppo_cfg,
            train_cfg,
            wolf_checkpoint,
            sheep_checkpoint,
            stop_file,
        ),
    )


def _config_section(data: Mapping[str, Any], name: str) -> Dict[str, Any]:
    value = data.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return dict(value)


def load_config_json(
    path: str | Path,
) -> tuple[EnvConfig, ObsConfig, RewardConfig, ModelConfig, PPOConfig, TrainConfig, str | None, str | None]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("config JSON root must be an object")
    nested = payload.get("configs")
    if isinstance(nested, dict):
        payload = nested

    env_cfg = dataclass_from_dict(EnvConfig, _config_section(payload, "EnvConfig"))
    obs_cfg = dataclass_from_dict(ObsConfig, _config_section(payload, "ObsConfig"))
    reward_cfg = dataclass_from_dict(RewardConfig, _config_section(payload, "RewardConfig"))
    model_cfg = dataclass_from_dict(ModelConfig, _config_section(payload, "ModelConfig"))
    ppo_data = _config_section(payload, "PPOConfig")
    if "lr" in ppo_data and "learning_rate" not in ppo_data:
        ppo_data["learning_rate"] = ppo_data["lr"]
    ppo_cfg = dataclass_from_dict(PPOConfig, ppo_data)
    train_cfg = dataclass_from_dict(TrainConfig, _config_section(payload, "TrainConfig"))

    checkpoints = _config_section(payload, "Checkpoints")
    wolf_checkpoint = str(checkpoints.get("wolf") or "") or None
    sheep_checkpoint = str(checkpoints.get("sheep") or "") or None
    return env_cfg, obs_cfg, reward_cfg, model_cfg, ppo_cfg, train_cfg, wolf_checkpoint, sheep_checkpoint


def _set_if_present(args: argparse.Namespace, arg_name: str, target: object, field_name: str) -> None:
    if hasattr(args, arg_name):
        setattr(target, field_name, getattr(args, arg_name))


def apply_arg_overrides(
    args: argparse.Namespace,
    env_cfg: EnvConfig,
    obs_cfg: ObsConfig,
    reward_cfg: RewardConfig,
    model_cfg: ModelConfig,
    ppo_cfg: PPOConfig,
    train_cfg: TrainConfig,
    wolf_checkpoint: str | None = None,
    sheep_checkpoint: str | None = None,
) -> tuple[str | None, str | None, str | None]:
    if hasattr(args, "seed"):
        env_cfg.seed = int(args.seed)
        train_cfg.seed = int(args.seed)

    env_arg_map = {
        "env_width": "width",
        "env_height": "height",
        "max_episode_steps": "max_episode_steps",
        "obstacles": "obstacle_count",
        "wolf_max_accel": "wolf_max_accel",
        "sheep_max_accel": "sheep_max_accel",
        "wolf_max_speed": "wolf_max_speed",
        "sheep_max_speed": "sheep_max_speed",
        "wolf_radius": "wolf_radius",
        "sheep_radius": "sheep_radius",
        "natural_speed_decay": "natural_speed_decay",
        "collision_bounce": "collision_bounce",
        "obstacle_radius_min": "obstacle_radius_min",
        "obstacle_radius_max": "obstacle_radius_max",
        "min_spawn_distance": "min_spawn_distance",
        "spawn_margin": "spawn_margin",
    }
    obs_arg_map = {
        "ray_count": "ray_count",
        "fov_sector_count": "fov_sector_count",
        "fov_samples_per_sector": "fov_samples_per_sector",
        "sensor_range": "sensor_range",
        "near_range": "near_range",
        "reference_episode_steps": "reference_episode_steps",
        "global_max_agent_speed": "global_max_agent_speed",
        "global_max_relative_speed": "global_max_relative_speed",
    }
    reward_arg_map = {
        "catch_reward": "catch_reward",
        "sheep_die_penalty": "sheep_die_penalty",
        "escape_reward": "escape_reward",
        "wolf_timeout_penalty": "wolf_timeout_penalty",
        "wolf_alive_penalty": "wolf_alive_penalty",
        "sheep_alive_reward": "sheep_alive_reward",
        "wolf_crash_penalty": "wolf_crash_penalty",
        "sheep_crash_penalty": "sheep_crash_penalty",
        "wolf_distance_coef": "wolf_distance_coef",
        "wolf_near_distance_coef": "wolf_near_distance_coef",
        "wolf_near_distance_range": "wolf_near_distance_range",
        "wolf_near_distance_power": "wolf_near_distance_power",
        "sheep_distance_coef": "sheep_distance_coef",
        "sheep_near_danger_coef": "sheep_near_danger_coef",
        "sheep_near_danger_range": "sheep_near_danger_range",
        "sheep_near_danger_power": "sheep_near_danger_power",
        "sheep_clearance_coef": "sheep_clearance_coef",
        "wolf_wall_stick_penalty": "wolf_wall_stick_penalty",
        "sheep_wall_stick_penalty": "sheep_wall_stick_penalty",
        "wall_stick_penalty_range": "wall_stick_penalty_range",
        "wall_stick_penalty_power": "wall_stick_penalty_power",
    }
    model_arg_map = {
        "d_model": "d_model",
        "n_head": "n_head",
        "n_layer": "n_layer",
        "ff_dim": "ff_dim",
        "dropout": "dropout",
    }
    ppo_arg_map = {
        "lr": "learning_rate",
        "gamma": "gamma",
        "gae_lambda": "gae_lambda",
        "ppo_epochs": "ppo_epochs",
        "minibatch_size": "minibatch_size",
        "clip_eps": "clip_eps",
        "entropy_coef": "entropy_coef",
        "value_coef": "value_coef",
        "value_clip_eps": "value_clip_eps",
        "value_huber_beta": "value_huber_beta",
        "max_grad_norm": "max_grad_norm",
        "target_kl": "target_kl",
    }
    train_arg_map = {
        "updates": "updates",
        "rollout_steps": "rollout_steps",
        "num_envs": "num_envs",
        "env_workers": "env_workers",
        "env_backend": "env_backend",
        "native_env_threads": "native_env_threads",
        "mode": "mode",
        "initial_training_role": "initial_training_role",
        "switch_interval": "switch_interval",
        "save_interval": "save_interval",
        "log_interval": "log_interval",
        "checkpoint_dir": "checkpoint_dir",
        "log_dir": "log_dir",
        "run_root": "run_root",
        "run_id": "run_id",
        "device": "device",
        "wolf_opponent_source": "wolf_opponent_source",
        "sheep_opponent_source": "sheep_opponent_source",
        "wolf_opponent_checkpoint": "wolf_opponent_checkpoint",
        "sheep_opponent_checkpoint": "sheep_opponent_checkpoint",
        "mix_current_ratio": "mix_current_ratio",
        "mix_pool_ratio": "mix_pool_ratio",
        "mix_rule_ratio": "mix_rule_ratio",
        "mix_random_ratio": "mix_random_ratio",
        "mix_checkpoint_ratio": "mix_checkpoint_ratio",
        "pool_max_size": "pool_max_size",
        "pool_refresh_interval": "pool_refresh_interval",
        "pool_current_run_only": "pool_current_run_only",
        "save_inactive_roles": "save_inactive_roles",
        "warmup_opponent_source": "warmup_opponent_source",
        "rule_noise": "rule_noise",
        "rule_avoidance_weight": "rule_avoidance_weight",
        "rule_chase_weight": "rule_chase_weight",
        "win_window": "win_window",
        "wolf_caught_threshold": "wolf_caught_threshold",
        "sheep_timeout_threshold": "sheep_timeout_threshold",
        "min_updates_before_switch": "min_updates_before_switch",
        "warmup_wolf_updates": "warmup_wolf_updates",
        "warmup_sheep_updates": "warmup_sheep_updates",
    }

    for arg_name, field_name in env_arg_map.items():
        _set_if_present(args, arg_name, env_cfg, field_name)
    for arg_name, field_name in obs_arg_map.items():
        _set_if_present(args, arg_name, obs_cfg, field_name)
    obs_cfg.__post_init__()
    for arg_name, field_name in reward_arg_map.items():
        _set_if_present(args, arg_name, reward_cfg, field_name)
    for arg_name, field_name in model_arg_map.items():
        _set_if_present(args, arg_name, model_cfg, field_name)
    for arg_name, field_name in ppo_arg_map.items():
        _set_if_present(args, arg_name, ppo_cfg, field_name)
    for arg_name, field_name in train_arg_map.items():
        _set_if_present(args, arg_name, train_cfg, field_name)

    if hasattr(args, "no_run_dir") and args.no_run_dir:
        train_cfg.use_run_dir = False
    if hasattr(args, "resume") and args.resume:
        train_cfg.resume = True
    if hasattr(args, "wolf"):
        wolf_checkpoint = args.wolf
    if hasattr(args, "sheep"):
        sheep_checkpoint = args.sheep
    stop_file = getattr(args, "stop_file", None) if hasattr(args, "stop_file") else None
    return wolf_checkpoint, sheep_checkpoint, stop_file


def resolve_runtime_seed(env_cfg: EnvConfig, train_cfg: TrainConfig) -> None:
    if int(train_cfg.seed) >= 0 and int(env_cfg.seed) >= 0:
        return
    seed = random.SystemRandom().randrange(0, 2**31)
    train_cfg.seed = seed
    env_cfg.seed = seed


def _path_exists(path_value: str | None) -> bool:
    return bool(path_value) and Path(str(path_value)).expanduser().exists()


def validate_configs(
    env_cfg: EnvConfig,
    obs_cfg: ObsConfig,
    reward_cfg: RewardConfig,
    model_cfg: ModelConfig,
    ppo_cfg: PPOConfig,
    train_cfg: TrainConfig,
    wolf_checkpoint: str | None = None,
    sheep_checkpoint: str | None = None,
) -> tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    require(train_cfg.updates > 0, "updates must be > 0")
    require(train_cfg.rollout_steps > 0, "rollout_steps must be > 0")
    require(train_cfg.num_envs > 0, "num_envs must be > 0")
    require(train_cfg.env_workers >= 0, "env_workers must be >= 0")
    require(train_cfg.env_backend in {"python", "cpp", "native"}, "env_backend must be one of: python, cpp, native")
    require(train_cfg.native_env_threads > 0, "native_env_threads must be > 0")
    require(train_cfg.save_interval > 0, "save_interval must be > 0")
    require(train_cfg.log_interval > 0, "log_interval must be > 0")
    require(
        ppo_cfg.minibatch_size <= train_cfg.rollout_steps * train_cfg.num_envs,
        "minibatch_size must be <= rollout_steps * num_envs",
    )

    require(0.0 < ppo_cfg.gamma <= 1.0, "gamma must be in (0, 1]")
    require(0.0 < ppo_cfg.gae_lambda <= 1.0, "gae_lambda must be in (0, 1]")
    require(ppo_cfg.clip_eps > 0.0, "clip_eps must be > 0")
    require(ppo_cfg.entropy_coef >= 0.0, "entropy_coef must be >= 0")
    require(ppo_cfg.value_coef >= 0.0, "value_coef must be >= 0")
    require(ppo_cfg.value_clip_eps >= 0.0, "value_clip_eps must be >= 0")
    require(ppo_cfg.value_huber_beta >= 0.0, "value_huber_beta must be >= 0")
    require(ppo_cfg.max_grad_norm > 0.0, "max_grad_norm must be > 0")
    require(ppo_cfg.target_kl >= 0.0, "target_kl must be >= 0")

    require(model_cfg.d_model > 0, "d_model must be > 0")
    require(model_cfg.n_head > 0, "n_head must be > 0")
    if model_cfg.n_head > 0:
        require(model_cfg.d_model % model_cfg.n_head == 0, "d_model must be divisible by n_head")
    require(model_cfg.n_layer > 0, "n_layer must be > 0")
    require(model_cfg.ff_dim > 0, "ff_dim must be > 0")
    require(0.0 <= model_cfg.dropout < 1.0, "dropout must be in [0, 1)")

    ratios = [
        train_cfg.mix_current_ratio,
        train_cfg.mix_pool_ratio,
        train_cfg.mix_rule_ratio,
        train_cfg.mix_random_ratio,
        train_cfg.mix_checkpoint_ratio,
    ]
    require(all(value >= 0.0 for value in ratios), "all mix ratios must be >= 0")
    if sum(ratios) <= 0.0:
        warnings.append("mix ratios sum to 0; opponent source mix will fall back to current")

    require(env_cfg.width > 0, "env width must be > 0")
    require(env_cfg.height > 0, "env height must be > 0")
    require(env_cfg.max_episode_steps > 0, "max_episode_steps must be > 0")
    require(env_cfg.wolf_max_speed > 0.0, "wolf_max_speed must be > 0")
    require(env_cfg.sheep_max_speed > 0.0, "sheep_max_speed must be > 0")
    require(env_cfg.wolf_radius > 0.0, "wolf_radius must be > 0")
    require(env_cfg.sheep_radius > 0.0, "sheep_radius must be > 0")
    require(0.0 <= env_cfg.collision_bounce <= 1.0, "collision_bounce must be between 0 and 1")
    require(env_cfg.obstacle_count >= 0, "obstacle_count must be >= 0")
    require(env_cfg.obstacle_radius_min <= env_cfg.obstacle_radius_max, "obstacle_radius_min must be <= obstacle_radius_max")
    require(
        env_cfg.min_spawn_distance > env_cfg.wolf_radius + env_cfg.sheep_radius,
        "min_spawn_distance must be greater than wolf_radius + sheep_radius",
    )
    require(obs_cfg.ray_count > 0, "ray_count must be > 0")
    require(obs_cfg.fov_sector_count > 0, "fov_sector_count must be > 0")
    require(obs_cfg.fov_samples_per_sector > 0, "fov_samples_per_sector must be > 0")
    require(obs_cfg.sensor_range > 0.0, "sensor_range must be > 0")
    require(obs_cfg.near_range > 0.0, "near_range must be > 0")
    require(reward_cfg.wall_stick_penalty_range >= 0.0, "wall_stick_penalty_range must be >= 0")
    require(reward_cfg.wall_stick_penalty_power >= 1.0, "wall_stick_penalty_power must be >= 1")

    if wolf_checkpoint and not _path_exists(wolf_checkpoint):
        errors.append(f"wolf checkpoint does not exist: {wolf_checkpoint}")
    if sheep_checkpoint and not _path_exists(sheep_checkpoint):
        errors.append(f"sheep checkpoint does not exist: {sheep_checkpoint}")
    for role, source, checkpoint in (
        ("wolf", train_cfg.wolf_opponent_source, train_cfg.wolf_opponent_checkpoint),
        ("sheep", train_cfg.sheep_opponent_source, train_cfg.sheep_opponent_checkpoint),
    ):
        if source == "checkpoint":
            if not checkpoint:
                errors.append(f"{role}_opponent_source is checkpoint but no {role}_opponent_checkpoint was provided")
            elif not _path_exists(checkpoint):
                errors.append(f"{role}_opponent_checkpoint does not exist: {checkpoint}")
    if train_cfg.mix_checkpoint_ratio > 0.0:
        if not train_cfg.wolf_opponent_checkpoint:
            warnings.append("mix_checkpoint_ratio > 0 but wolf_opponent_checkpoint is empty; wolf checkpoint source will fall back")
        if not train_cfg.sheep_opponent_checkpoint:
            warnings.append("mix_checkpoint_ratio > 0 but sheep_opponent_checkpoint is empty; sheep checkpoint source will fall back")

    step_reward_wolf = abs(reward_cfg.wolf_alive_penalty) * env_cfg.max_episode_steps
    step_reward_sheep = abs(reward_cfg.sheep_alive_reward) * env_cfg.max_episode_steps
    if abs(reward_cfg.catch_reward) < step_reward_wolf:
        warnings.append("catch_reward is smaller than cumulative wolf_alive_penalty magnitude")
    if abs(reward_cfg.escape_reward) < step_reward_sheep:
        warnings.append("escape_reward is smaller than cumulative sheep_alive_reward magnitude")
    if abs(reward_cfg.wolf_alive_penalty) > 0.2:
        warnings.append("wolf_alive_penalty is large; wolf may learn unsafe rushing")
    if reward_cfg.sheep_alive_reward > 0.2:
        warnings.append("sheep_alive_reward is large; sheep may over-optimize stalling")
    if abs(reward_cfg.sheep_crash_penalty) > 20.0:
        warnings.append("sheep_crash_penalty is large; sheep may become overly conservative")
    if abs(reward_cfg.sheep_wall_stick_penalty) > 0.2:
        warnings.append("sheep_wall_stick_penalty is large; sheep may over-prioritize leaving walls")
    if abs(reward_cfg.wolf_wall_stick_penalty) > 0.2:
        warnings.append("wolf_wall_stick_penalty is large; wolf may over-prioritize leaving walls")
    if reward_cfg.wolf_distance_coef > 30.0:
        warnings.append("wolf_distance_coef is large; wolf may ignore obstacle safety")
    if abs(reward_cfg.wolf_near_distance_range - obs_cfg.near_range) > obs_cfg.near_range * 0.5:
        warnings.append("wolf_near_distance_range differs substantially from ObsConfig.near_range")
    if abs(reward_cfg.sheep_near_danger_range - obs_cfg.near_range) > obs_cfg.near_range * 0.5:
        warnings.append("sheep_near_danger_range differs substantially from ObsConfig.near_range")

    return errors, warnings


def enforce_valid_configs(
    env_cfg: EnvConfig,
    obs_cfg: ObsConfig,
    reward_cfg: RewardConfig,
    model_cfg: ModelConfig,
    ppo_cfg: PPOConfig,
    train_cfg: TrainConfig,
    wolf_checkpoint: str | None = None,
    sheep_checkpoint: str | None = None,
) -> List[str]:
    errors, warnings = validate_configs(
        env_cfg,
        obs_cfg,
        reward_cfg,
        model_cfg,
        ppo_cfg,
        train_cfg,
        wolf_checkpoint,
        sheep_checkpoint,
    )
    if errors:
        raise ValueError("\n".join(f"- {item}" for item in errors))
    return warnings


def save_checkpoint(
    agent: PPOAgent,
    role: Role,
    update: int,
    global_step: int,
    trained_updates: int,
    eligible_for_pool: bool,
    config_hash: str,
    train_cfg: TrainConfig,
    env_cfg: EnvConfig,
    obs_cfg: ObsConfig,
    reward_cfg: RewardConfig,
    model_cfg: ModelConfig,
    ppo_cfg: PPOConfig,
) -> Path:
    path = Path(train_cfg.checkpoint_dir) / role / f"{role}_ppo_update_{update:06d}.pt"
    metadata = {
        "role": role,
        "run_id": str(train_cfg.run_id),
        "update": int(update),
        "global_step": int(global_step),
        "trained_updates": int(trained_updates),
        "eligible_for_pool": bool(eligible_for_pool),
        "config_hash": str(config_hash),
        "configs": config_to_dict(env_cfg, obs_cfg, reward_cfg, model_cfg, ppo_cfg, train_cfg),
    }
    agent.save(path, metadata=metadata)
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return path


def open_log(log_dir: str, resume: bool = False):
    path = Path(log_dir) / "train.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "update",
        "run_id",
        "global_step",
        "update_seconds",
        "steps_per_sec",
        "rollout_seconds",
        "rollout_steps_per_sec",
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
        "checkpoint_seconds",
        "log_write_seconds",
        "other_seconds",
        "phase",
        "training_role",
        "roles",
        "wolf_policy_source",
        "sheep_policy_source",
        "wolf_opponent_source",
        "sheep_opponent_source",
        "wolf_opponent_checkpoint",
        "sheep_opponent_checkpoint",
        "current_action_ratio",
        "pool_action_ratio",
        "rule_action_ratio",
        "random_action_ratio",
        "checkpoint_action_ratio",
        "wolf_current_action_ratio",
        "wolf_pool_action_ratio",
        "wolf_rule_action_ratio",
        "wolf_random_action_ratio",
        "wolf_checkpoint_action_ratio",
        "sheep_current_action_ratio",
        "sheep_pool_action_ratio",
        "sheep_rule_action_ratio",
        "sheep_random_action_ratio",
        "sheep_checkpoint_action_ratio",
        "switch_reason",
        "episodes",
        "caught_rate_100",
        "timeout_rate_100",
        "wolf_crash_rate_100",
        "sheep_crash_rate_100",
        "wolf_crash_speed_mean_100",
        "sheep_crash_speed_mean_100",
        "ep_len_mean_100",
        "wolf_return_mean_100",
        "sheep_return_mean_100",
        "wolf_policy_loss",
        "wolf_value_loss",
        "wolf_entropy",
        "wolf_approx_kl",
        "wolf_clip_fraction",
        "wolf_grad_norm",
        "wolf_explained_variance",
        "wolf_skipped_minibatches",
        "sheep_policy_loss",
        "sheep_value_loss",
        "sheep_entropy",
        "sheep_approx_kl",
        "sheep_clip_fraction",
        "sheep_grad_norm",
        "sheep_explained_variance",
        "sheep_skipped_minibatches",
    ]
    new_file = not path.exists()
    if path.exists():
        if not resume:
            try:
                rotated = path.with_name(f"train_previous_{int(time.time())}.csv")
                path.replace(rotated)
                new_file = True
                print(f"rotated existing metric log to {rotated}", flush=True)
            except OSError:
                new_file = True
        else:
            try:
                with path.open("r", newline="", encoding="utf-8") as existing:
                    reader = csv.reader(existing)
                    existing_header = next(reader, [])
                if existing_header != fieldnames:
                    rotated = path.with_name(f"train_legacy_{int(time.time())}.csv")
                    path.replace(rotated)
                    new_file = True
                    print(f"rotated old metric log to {rotated}", flush=True)
            except OSError:
                new_file = True

    f = path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if new_file:
        writer.writeheader()
    return f, writer


def _role_set_label(roles: Set[Role]) -> str:
    return "+".join(sorted(roles))


def _opposite(role: Role) -> Role:
    return "sheep" if role == "wolf" else "wolf"


def _warmup_updates_for_role(role: Role, train_cfg: TrainConfig) -> int:
    if role == "wolf":
        return max(0, int(train_cfg.warmup_wolf_updates))
    return max(0, int(train_cfg.warmup_sheep_updates))


def _training_context(
    update: int,
    train_cfg: TrainConfig,
    scheduler: RoleScheduler,
    dynamic_role: Role,
) -> tuple[Set[Role], str, str]:
    if train_cfg.mode == "win_rate_switch":
        return {dynamic_role}, "win_rate_switch", dynamic_role
    if train_cfg.mode == "curriculum":
        first_role: Role = "sheep" if train_cfg.initial_training_role == "sheep" else "wolf"
        second_role = _opposite(first_role)
        first_updates = _warmup_updates_for_role(first_role, train_cfg)
        second_updates = _warmup_updates_for_role(second_role, train_cfg)
        if update <= first_updates:
            return {first_role}, f"warmup_{first_role}", first_role
        if update <= first_updates + second_updates:
            return {second_role}, f"warmup_{second_role}", second_role

        schedule_index = update - first_updates - second_updates - 1
        if first_role == "sheep":
            schedule_index += max(1, int(train_cfg.switch_interval))
        roles = scheduler.roles_for_update(schedule_index)
        return roles, "selfplay", _role_set_label(roles)
    roles = scheduler.roles_for_update(update - 1)
    return roles, train_cfg.mode, _role_set_label(roles)


def _source_for_role(role: Role, train_cfg: TrainConfig, phase: str) -> str:
    if phase == "warmup_wolf" and role == "sheep":
        return train_cfg.warmup_opponent_source
    if phase == "warmup_sheep" and role == "wolf":
        return train_cfg.warmup_opponent_source
    return train_cfg.wolf_opponent_source if role == "wolf" else train_cfg.sheep_opponent_source


def train(
    env_cfg: EnvConfig,
    obs_cfg: ObsConfig,
    reward_cfg: RewardConfig,
    model_cfg: ModelConfig,
    ppo_cfg: PPOConfig,
    train_cfg: TrainConfig,
    wolf_checkpoint: str | None = None,
    sheep_checkpoint: str | None = None,
    stop_file: str | None = None,
    paths_prepared: bool = False,
) -> None:
    set_global_seed(train_cfg.seed)
    if not paths_prepared:
        prepare_run_paths(train_cfg)
    resolved_config_path = write_resolved_config(
        env_cfg,
        obs_cfg,
        reward_cfg,
        model_cfg,
        ppo_cfg,
        train_cfg,
        wolf_checkpoint,
        sheep_checkpoint,
        stop_file,
    )
    cfg_hash = training_config_hash(env_cfg, obs_cfg, reward_cfg, model_cfg, ppo_cfg)
    print(
        f"run_id={train_cfg.run_id or 'none'} checkpoints={train_cfg.checkpoint_dir} "
        f"logs={train_cfg.log_dir} config_hash={cfg_hash} resolved_config={resolved_config_path}",
        flush=True,
    )
    vec_env = make_vector_env(
        train_cfg.num_envs,
        train_cfg.env_workers,
        env_cfg,
        reward_cfg,
        obs_cfg,
        train_cfg.seed,
        backend=train_cfg.env_backend,
        native_env_threads=train_cfg.native_env_threads,
    )
    use_batched_rollout = bool(getattr(vec_env, "supports_batched_rollout", False))
    observations = vec_env.reset_batched() if use_batched_rollout else vec_env.reset()
    obs_shape = vec_env.observation_shape
    actual_workers = 1 if train_cfg.env_backend in {"cpp", "native"} else resolve_env_workers(train_cfg.num_envs, train_cfg.env_workers)
    print(
        f"envs={train_cfg.num_envs} env_backend={train_cfg.env_backend} env_workers={actual_workers} "
        f"native_env_threads={train_cfg.native_env_threads} "
        f"envs_per_update={train_cfg.num_envs * train_cfg.rollout_steps}",
        flush=True,
    )

    wolf_agent = PPOAgent(obs_shape, ACTION_DIM, model_cfg, ppo_cfg, train_cfg.device)
    sheep_agent = PPOAgent(obs_shape, ACTION_DIM, model_cfg, ppo_cfg, train_cfg.device)
    trained_updates_by_role: Dict[Role, int] = {"wolf": 0, "sheep": 0}
    if wolf_checkpoint:
        metadata = wolf_agent.load(wolf_checkpoint, load_optimizer=False)
        trained_updates_by_role["wolf"] = int(metadata.get("trained_updates", metadata.get("update", 0)))
        print(f"Loaded wolf checkpoint: {wolf_checkpoint}")
    if sheep_checkpoint:
        metadata = sheep_agent.load(sheep_checkpoint, load_optimizer=False)
        trained_updates_by_role["sheep"] = int(metadata.get("trained_updates", metadata.get("update", 0)))
        print(f"Loaded sheep checkpoint: {sheep_checkpoint}")

    scheduler_mode = "alternate" if train_cfg.mode in ("win_rate_switch", "curriculum") else train_cfg.mode
    scheduler = RoleScheduler(scheduler_mode, train_cfg.switch_interval)
    rng = np.random.default_rng(train_cfg.seed + 12345)
    checkpoint_pool = CheckpointPool(
        train_cfg.checkpoint_dir,
        train_cfg.pool_max_size,
        run_id=train_cfg.run_id,
        current_run_only=train_cfg.pool_current_run_only,
        config_hash=cfg_hash,
    )
    checkpoint_cache = CheckpointAgentCache(train_cfg.device)
    opponent_selector = OpponentSelector(
        train_cfg.num_envs,
        rng,
        checkpoint_pool,
        checkpoint_cache,
        {
            "current": train_cfg.mix_current_ratio,
            "pool": train_cfg.mix_pool_ratio,
            "rule": train_cfg.mix_rule_ratio,
            "random": train_cfg.mix_random_ratio,
            "checkpoint": train_cfg.mix_checkpoint_ratio,
        },
        {
            "wolf": train_cfg.wolf_opponent_checkpoint or None,
            "sheep": train_cfg.sheep_opponent_checkpoint or None,
        },
        train_cfg.rule_noise,
        train_cfg.rule_avoidance_weight,
        train_cfg.rule_chase_weight,
    )
    dynamic_training_role: Role = "wolf" if train_cfg.initial_training_role != "sheep" else "sheep"
    updates_since_switch = 0
    log_file, log_writer = open_log(train_cfg.log_dir, resume=train_cfg.resume)

    metric_window = max(1, int(train_cfg.win_window))
    episode_results: deque[str] = deque(maxlen=metric_window)
    episode_lengths: deque[int] = deque(maxlen=metric_window)
    wolf_returns: deque[float] = deque(maxlen=metric_window)
    sheep_returns: deque[float] = deque(maxlen=metric_window)
    wolf_crashed_episodes: deque[bool] = deque(maxlen=metric_window)
    sheep_crashed_episodes: deque[bool] = deque(maxlen=metric_window)
    wolf_crash_speeds: deque[float] = deque(maxlen=metric_window)
    sheep_crash_speeds: deque[float] = deque(maxlen=metric_window)
    running_wolf_returns = np.zeros(train_cfg.num_envs, dtype=np.float32)
    running_sheep_returns = np.zeros(train_cfg.num_envs, dtype=np.float32)
    running_lengths = np.zeros(train_cfg.num_envs, dtype=np.int64)
    running_wolf_crashed = np.zeros(train_cfg.num_envs, dtype=np.bool_)
    running_sheep_crashed = np.zeros(train_cfg.num_envs, dtype=np.bool_)
    running_wolf_crash_speed = np.zeros(train_cfg.num_envs, dtype=np.float32)
    running_sheep_crash_speed = np.zeros(train_cfg.num_envs, dtype=np.float32)
    episodes = 0
    global_step = 0
    prev_phase = ""
    prev_roles: Set[Role] = set()

    try:
        for update in range(1, int(train_cfg.updates) + 1):
            update_started = time.perf_counter()
            if update == 1 or (train_cfg.pool_refresh_interval > 0 and update % int(train_cfg.pool_refresh_interval) == 0):
                checkpoint_pool.refresh()
            train_roles, phase, training_role_label = _training_context(
                update,
                train_cfg,
                scheduler,
                dynamic_training_role,
            )
            if phase != prev_phase or train_roles != prev_roles:
                opponent_selector.reset_sources()
                prev_phase = phase
                prev_roles = set(train_roles)
            buffers: Dict[Role, VectorRolloutBuffer] = {
                role: VectorRolloutBuffer(train_cfg.rollout_steps, train_cfg.num_envs, obs_shape, ACTION_DIM)
                for role in train_roles
            }
            source_counts = {"current": 0, "pool": 0, "rule": 0, "random": 0, "checkpoint": 0}
            source_counts_by_role = {
                "wolf": {"current": 0, "pool": 0, "rule": 0, "random": 0, "checkpoint": 0},
                "sheep": {"current": 0, "pool": 0, "rule": 0, "random": 0, "checkpoint": 0},
            }
            wolf_policy_summary = "current" if "wolf" in train_roles else ""
            sheep_policy_summary = "current" if "sheep" in train_roles else ""
            rollout_seconds = 0.0
            obs_prepare_seconds = 0.0
            policy_seconds = 0.0
            opponent_policy_seconds = 0.0
            action_pack_seconds = 0.0
            env_step_seconds = 0.0
            buffer_add_seconds = 0.0
            episode_stats_seconds = 0.0
            post_rollout_value_seconds = 0.0
            gae_seconds = 0.0
            ppo_update_seconds = 0.0
            checkpoint_seconds = 0.0

            rollout_started = time.perf_counter()
            for _ in range(train_cfg.rollout_steps):
                obs_prepare_started = time.perf_counter()
                wolf_obs = role_obs_batch(observations, "wolf")
                sheep_obs = role_obs_batch(observations, "sheep")
                obs_prepare_seconds += time.perf_counter() - obs_prepare_started
                policy_started = time.perf_counter()
                wolf_actions, wolf_logp, wolf_values, wolf_counts, wolf_policy_summary = opponent_selector.act(
                    "wolf",
                    wolf_obs,
                    wolf_agent,
                    _source_for_role("wolf", train_cfg, phase),
                    force_current="wolf" in train_roles,
                )
                wolf_policy_elapsed = time.perf_counter() - policy_started
                if "wolf" in train_roles:
                    policy_seconds += wolf_policy_elapsed
                else:
                    opponent_policy_seconds += wolf_policy_elapsed

                policy_started = time.perf_counter()
                sheep_actions, sheep_logp, sheep_values, sheep_counts, sheep_policy_summary = opponent_selector.act(
                    "sheep",
                    sheep_obs,
                    sheep_agent,
                    _source_for_role("sheep", train_cfg, phase),
                    force_current="sheep" in train_roles,
                )
                sheep_policy_elapsed = time.perf_counter() - policy_started
                if "sheep" in train_roles:
                    policy_seconds += sheep_policy_elapsed
                else:
                    opponent_policy_seconds += sheep_policy_elapsed

                for name in source_counts:
                    wolf_count = int(wolf_counts.get(name, 0))
                    sheep_count = int(sheep_counts.get(name, 0))
                    source_counts_by_role["wolf"][name] += wolf_count
                    source_counts_by_role["sheep"][name] += sheep_count
                    source_counts[name] += wolf_count + sheep_count

                action_pack_started = time.perf_counter()
                if use_batched_rollout:
                    action_batch = pack_action_batch(wolf_actions, sheep_actions)
                else:
                    action_batch = [
                        {
                            "wolf": wolf_actions[env_idx].astype(np.float32, copy=False),
                            "sheep": sheep_actions[env_idx].astype(np.float32, copy=False),
                        }
                        for env_idx in range(train_cfg.num_envs)
                    ]
                action_pack_seconds += time.perf_counter() - action_pack_started
                env_step_started = time.perf_counter()
                if use_batched_rollout:
                    next_observations, rewards_by_role, dones, infos = vec_env.step_batched(
                        action_batch,
                        copy_observation=False,
                    )
                    wolf_rewards = rewards_by_role[:, ROLE_INDEX["wolf"]]
                    sheep_rewards = rewards_by_role[:, ROLE_INDEX["sheep"]]
                else:
                    next_observations, rewards_by_role, dones, infos = vec_env.step(action_batch)
                    wolf_rewards = rewards_by_role["wolf"]
                    sheep_rewards = rewards_by_role["sheep"]
                env_step_seconds += time.perf_counter() - env_step_started

                episode_stats_started = time.perf_counter()
                if use_batched_rollout:
                    done_indices = np.flatnonzero(dones)
                    for env_idx in done_indices:
                        episodes += 1
                        episode_results.append(result_name(int(infos["result_code"][env_idx])))
                        episode_lengths.append(int(infos["episode_length"][env_idx]))
                        wolf_returns.append(float(infos["episode_wolf_return"][env_idx]))
                        sheep_returns.append(float(infos["episode_sheep_return"][env_idx]))
                        wolf_crashed_episodes.append(bool(infos["episode_wolf_crashed"][env_idx]))
                        sheep_crashed_episodes.append(bool(infos["episode_sheep_crashed"][env_idx]))
                        wolf_crash_speeds.append(float(infos["episode_wolf_crash_speed"][env_idx]))
                        sheep_crash_speeds.append(float(infos["episode_sheep_crash_speed"][env_idx]))
                else:
                    for env_idx, info in enumerate(infos):
                        running_wolf_returns[env_idx] += float(wolf_rewards[env_idx])
                        running_sheep_returns[env_idx] += float(sheep_rewards[env_idx])
                        running_lengths[env_idx] += 1
                        if bool(info.get("wolf_crashed", False)):
                            running_wolf_crashed[env_idx] = True
                        if bool(info.get("sheep_crashed", False)):
                            running_sheep_crashed[env_idx] = True
                        running_wolf_crash_speed[env_idx] += float(info.get("wolf_crash_speed", 0.0))
                        running_sheep_crash_speed[env_idx] += float(info.get("sheep_crash_speed", 0.0))

                        if bool(dones[env_idx]):
                            episodes += 1
                            episode_results.append(str(info.get("result", "unknown")))
                            episode_lengths.append(int(running_lengths[env_idx]))
                            wolf_returns.append(float(running_wolf_returns[env_idx]))
                            sheep_returns.append(float(running_sheep_returns[env_idx]))
                            wolf_crashed_episodes.append(bool(running_wolf_crashed[env_idx]))
                            sheep_crashed_episodes.append(bool(running_sheep_crashed[env_idx]))
                            wolf_crash_speeds.append(float(running_wolf_crash_speed[env_idx]))
                            sheep_crash_speeds.append(float(running_sheep_crash_speed[env_idx]))
                            running_wolf_returns[env_idx] = 0.0
                            running_sheep_returns[env_idx] = 0.0
                            running_lengths[env_idx] = 0
                            running_wolf_crashed[env_idx] = False
                            running_sheep_crashed[env_idx] = False
                            running_wolf_crash_speed[env_idx] = 0.0
                            running_sheep_crash_speed[env_idx] = 0.0

                if "wolf" not in train_roles:
                    opponent_selector.resample_done("wolf", dones, _source_for_role("wolf", train_cfg, phase))
                if "sheep" not in train_roles:
                    opponent_selector.resample_done("sheep", dones, _source_for_role("sheep", train_cfg, phase))
                episode_stats_seconds += time.perf_counter() - episode_stats_started

                buffer_add_started = time.perf_counter()
                if "wolf" in train_roles:
                    buffers["wolf"].add(wolf_obs, wolf_actions, wolf_rewards, dones, wolf_logp, wolf_values)
                if "sheep" in train_roles:
                    buffers["sheep"].add(
                        sheep_obs,
                        sheep_actions,
                        sheep_rewards,
                        dones,
                        sheep_logp,
                        sheep_values,
                    )
                buffer_add_seconds += time.perf_counter() - buffer_add_started

                observations = next_observations
                global_step += int(train_cfg.num_envs)
            rollout_seconds = time.perf_counter() - rollout_started

            update_stats: Dict[str, Dict[str, float]] = {"wolf": {}, "sheep": {}}
            if "wolf" in train_roles:
                value_started = time.perf_counter()
                last_wolf_obs = role_obs_batch(observations, "wolf")
                last_wolf_values = wolf_agent.value_batch(last_wolf_obs)
                post_rollout_value_seconds += time.perf_counter() - value_started
                gae_started = time.perf_counter()
                buffers["wolf"].finish(last_wolf_values, ppo_cfg.gamma, ppo_cfg.gae_lambda)
                gae_seconds += time.perf_counter() - gae_started
                ppo_update_started = time.perf_counter()
                update_stats["wolf"] = wolf_agent.update(buffers["wolf"])
                ppo_update_seconds += time.perf_counter() - ppo_update_started
            if "sheep" in train_roles:
                value_started = time.perf_counter()
                last_sheep_obs = role_obs_batch(observations, "sheep")
                last_sheep_values = sheep_agent.value_batch(last_sheep_obs)
                post_rollout_value_seconds += time.perf_counter() - value_started
                gae_started = time.perf_counter()
                buffers["sheep"].finish(last_sheep_values, ppo_cfg.gamma, ppo_cfg.gae_lambda)
                gae_seconds += time.perf_counter() - gae_started
                ppo_update_started = time.perf_counter()
                update_stats["sheep"] = sheep_agent.update(buffers["sheep"])
                ppo_update_seconds += time.perf_counter() - ppo_update_started
            for role in train_roles:
                trained_updates_by_role[role] += 1

            stop_requested = bool(stop_file and Path(stop_file).exists())
            saved_paths: List[Path] = []
            checkpoint_started = time.perf_counter()
            if update % int(train_cfg.save_interval) == 0 or update == int(train_cfg.updates) or stop_requested:
                roles_to_save = {"wolf", "sheep"}
                for role in sorted(roles_to_save):
                    agent = wolf_agent if role == "wolf" else sheep_agent
                    trained_updates = trained_updates_by_role[role]
                    saved_paths.append(
                        save_checkpoint(
                            agent,
                            role,
                            update,
                            global_step,
                            trained_updates,
                            eligible_for_pool=trained_updates > 0,
                            config_hash=cfg_hash,
                            train_cfg=train_cfg,
                            env_cfg=env_cfg,
                            obs_cfg=obs_cfg,
                            reward_cfg=reward_cfg,
                            model_cfg=model_cfg,
                            ppo_cfg=ppo_cfg,
                        )
                    )
                checkpoint_pool.refresh()
            checkpoint_seconds = time.perf_counter() - checkpoint_started

            caught_rate = episode_results.count("caught") / max(1, len(episode_results))
            timeout_rate = episode_results.count("timeout") / max(1, len(episode_results))
            wolf_crash_rate = float(np.mean(wolf_crashed_episodes)) if wolf_crashed_episodes else 0.0
            sheep_crash_rate = float(np.mean(sheep_crashed_episodes)) if sheep_crashed_episodes else 0.0
            wolf_crash_speed_mean = float(np.mean(wolf_crash_speeds)) if wolf_crash_speeds else 0.0
            sheep_crash_speed_mean = float(np.mean(sheep_crash_speeds)) if sheep_crash_speeds else 0.0
            update_seconds = max(1e-8, time.perf_counter() - update_started)
            steps_per_sec = float(train_cfg.num_envs * train_cfg.rollout_steps) / update_seconds
            rollout_steps_per_sec = float(train_cfg.num_envs * train_cfg.rollout_steps) / max(1e-8, rollout_seconds)
            total_action_decisions = max(1, train_cfg.num_envs * train_cfg.rollout_steps * 2)
            role_action_decisions = max(1, train_cfg.num_envs * train_cfg.rollout_steps)
            switch_reason = ""
            updates_since_switch += 1
            if train_cfg.mode == "win_rate_switch" and updates_since_switch >= int(train_cfg.min_updates_before_switch):
                if dynamic_training_role == "wolf" and caught_rate >= float(train_cfg.wolf_caught_threshold):
                    dynamic_training_role = "sheep"
                    updates_since_switch = 0
                    opponent_selector.reset_sources()
                    switch_reason = "wolf_caught_threshold"
                elif dynamic_training_role == "sheep" and timeout_rate >= float(train_cfg.sheep_timeout_threshold):
                    dynamic_training_role = "wolf"
                    updates_since_switch = 0
                    opponent_selector.reset_sources()
                    switch_reason = "sheep_timeout_threshold"
            measured_seconds = (
                rollout_seconds
                + post_rollout_value_seconds
                + gae_seconds
                + ppo_update_seconds
                + checkpoint_seconds
            )
            other_seconds = max(0.0, update_seconds - measured_seconds)
            log_row = {
                "update": update,
                "run_id": train_cfg.run_id,
                "global_step": global_step,
                "update_seconds": update_seconds,
                "steps_per_sec": steps_per_sec,
                "rollout_seconds": rollout_seconds,
                "rollout_steps_per_sec": rollout_steps_per_sec,
                "obs_prepare_seconds": obs_prepare_seconds,
                "policy_seconds": policy_seconds,
                "opponent_policy_seconds": opponent_policy_seconds,
                "action_pack_seconds": action_pack_seconds,
                "env_step_seconds": env_step_seconds,
                "buffer_add_seconds": buffer_add_seconds,
                "episode_stats_seconds": episode_stats_seconds,
                "post_rollout_value_seconds": post_rollout_value_seconds,
                "gae_seconds": gae_seconds,
                "ppo_update_seconds": ppo_update_seconds,
                "checkpoint_seconds": checkpoint_seconds,
                "log_write_seconds": 0.0,
                "other_seconds": other_seconds,
                "phase": phase,
                "training_role": training_role_label,
                "roles": _role_set_label(train_roles),
                "wolf_policy_source": wolf_policy_summary,
                "sheep_policy_source": sheep_policy_summary,
                "wolf_opponent_source": "" if "wolf" in train_roles else _source_for_role("wolf", train_cfg, phase),
                "sheep_opponent_source": "" if "sheep" in train_roles else _source_for_role("sheep", train_cfg, phase),
                "wolf_opponent_checkpoint": opponent_selector.checkpoint_summary("wolf"),
                "sheep_opponent_checkpoint": opponent_selector.checkpoint_summary("sheep"),
                "current_action_ratio": source_counts["current"] / total_action_decisions,
                "pool_action_ratio": source_counts["pool"] / total_action_decisions,
                "rule_action_ratio": source_counts["rule"] / total_action_decisions,
                "random_action_ratio": source_counts["random"] / total_action_decisions,
                "checkpoint_action_ratio": source_counts["checkpoint"] / total_action_decisions,
                "wolf_current_action_ratio": source_counts_by_role["wolf"]["current"] / role_action_decisions,
                "wolf_pool_action_ratio": source_counts_by_role["wolf"]["pool"] / role_action_decisions,
                "wolf_rule_action_ratio": source_counts_by_role["wolf"]["rule"] / role_action_decisions,
                "wolf_random_action_ratio": source_counts_by_role["wolf"]["random"] / role_action_decisions,
                "wolf_checkpoint_action_ratio": source_counts_by_role["wolf"]["checkpoint"] / role_action_decisions,
                "sheep_current_action_ratio": source_counts_by_role["sheep"]["current"] / role_action_decisions,
                "sheep_pool_action_ratio": source_counts_by_role["sheep"]["pool"] / role_action_decisions,
                "sheep_rule_action_ratio": source_counts_by_role["sheep"]["rule"] / role_action_decisions,
                "sheep_random_action_ratio": source_counts_by_role["sheep"]["random"] / role_action_decisions,
                "sheep_checkpoint_action_ratio": source_counts_by_role["sheep"]["checkpoint"] / role_action_decisions,
                "switch_reason": switch_reason,
                "episodes": episodes,
                "caught_rate_100": caught_rate,
                "timeout_rate_100": timeout_rate,
                "wolf_crash_rate_100": wolf_crash_rate,
                "sheep_crash_rate_100": sheep_crash_rate,
                "wolf_crash_speed_mean_100": wolf_crash_speed_mean,
                "sheep_crash_speed_mean_100": sheep_crash_speed_mean,
                "ep_len_mean_100": float(np.mean(episode_lengths)) if episode_lengths else 0.0,
                "wolf_return_mean_100": float(np.mean(wolf_returns)) if wolf_returns else 0.0,
                "sheep_return_mean_100": float(np.mean(sheep_returns)) if sheep_returns else 0.0,
                "wolf_policy_loss": update_stats["wolf"].get("policy_loss", 0.0),
                "wolf_value_loss": update_stats["wolf"].get("value_loss", 0.0),
                "wolf_entropy": update_stats["wolf"].get("entropy", 0.0),
                "wolf_approx_kl": update_stats["wolf"].get("approx_kl", 0.0),
                "wolf_clip_fraction": update_stats["wolf"].get("clip_fraction", 0.0),
                "wolf_grad_norm": update_stats["wolf"].get("grad_norm", 0.0),
                "wolf_explained_variance": update_stats["wolf"].get("explained_variance", 0.0),
                "wolf_skipped_minibatches": update_stats["wolf"].get("skipped_minibatches", 0.0),
                "sheep_policy_loss": update_stats["sheep"].get("policy_loss", 0.0),
                "sheep_value_loss": update_stats["sheep"].get("value_loss", 0.0),
                "sheep_entropy": update_stats["sheep"].get("entropy", 0.0),
                "sheep_approx_kl": update_stats["sheep"].get("approx_kl", 0.0),
                "sheep_clip_fraction": update_stats["sheep"].get("clip_fraction", 0.0),
                "sheep_grad_norm": update_stats["sheep"].get("grad_norm", 0.0),
                "sheep_explained_variance": update_stats["sheep"].get("explained_variance", 0.0),
                "sheep_skipped_minibatches": update_stats["sheep"].get("skipped_minibatches", 0.0),
            }
            log_write_started = time.perf_counter()
            if update % int(train_cfg.log_interval) == 0:
                saved_note = f" saved={','.join(str(p) for p in saved_paths)}" if saved_paths else ""
                skipped_note = ""
                skipped_wolf = float(log_row["wolf_skipped_minibatches"])
                skipped_sheep = float(log_row["sheep_skipped_minibatches"])
                if skipped_wolf > 0.0 or skipped_sheep > 0.0:
                    skipped_note = f" skipped_mb=({skipped_wolf:.1f},{skipped_sheep:.1f})"
                print(
                    f"update={update}/{train_cfg.updates} step={global_step} roles={log_row['roles']} "
                    f"phase={phase} wolf_src={log_row['wolf_policy_source']} sheep_src={log_row['sheep_policy_source']} "
                    f"sps={steps_per_sec:.1f} "
                    f"episodes={episodes} caught100={caught_rate:.2f} timeout100={timeout_rate:.2f} "
                    f"crash100=({wolf_crash_rate:.2f},{sheep_crash_rate:.2f}) "
                    f"wolf_ret100={log_row['wolf_return_mean_100']:.2f} "
                    f"sheep_ret100={log_row['sheep_return_mean_100']:.2f}"
                    f" timing=rollout:{rollout_seconds:.2f}s obs:{obs_prepare_seconds:.2f}s "
                    f"pack:{action_pack_seconds:.2f}s env:{env_step_seconds:.2f}s "
                    f"policy:{policy_seconds + opponent_policy_seconds:.2f}s ppo:{ppo_update_seconds:.2f}s"
                    + skipped_note
                    + saved_note,
                    flush=True,
                )
                if switch_reason:
                    print(f"switch_reason={switch_reason}; next_training_role={dynamic_training_role}", flush=True)
            log_row["log_write_seconds"] = time.perf_counter() - log_write_started
            log_writer.writerow(log_row)
            log_file.flush()

            if stop_requested:
                print(f"stop requested after update {update}; final checkpoints saved.", flush=True)
                break
    finally:
        vec_env.close()
        log_file.close()


def _add_arg(
    parser: argparse.ArgumentParser,
    defaults: bool,
    *flags: str,
    default: object = None,
    **kwargs: Any,
) -> None:
    kwargs["default"] = default if defaults else argparse.SUPPRESS
    parser.add_argument(*flags, **kwargs)


def build_arg_parser(defaults: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train standalone Wolf vs Sheep Transformer PPO agents")
    parser.add_argument("--config-json", default=None, help="Load full training config from JSON.")
    parser.add_argument("--dump-effective-config", default=None, help="Write the resolved effective config JSON.")
    parser.add_argument("--dry-run-config", action="store_true", default=False, help="Validate and print config only.")

    _add_arg(parser, defaults, "--updates", type=int, default=TrainConfig.updates)
    _add_arg(parser, defaults, "--rollout-steps", type=int, default=TrainConfig.rollout_steps)
    _add_arg(parser, defaults, "--num-envs", type=int, default=TrainConfig.num_envs)
    _add_arg(
        parser,
        defaults,
        "--env-workers",
        type=int,
        default=TrainConfig.env_workers,
        help="Parallel environment worker processes. 0 = auto, 1 = serial.",
    )
    _add_arg(parser, defaults, "--env-backend", choices=["python", "cpp", "native"], default=TrainConfig.env_backend)
    _add_arg(parser, defaults, "--native-env-threads", type=int, default=TrainConfig.native_env_threads)
    _add_arg(
        parser,
        defaults,
        "--mode",
        choices=["both", "alternate", "wolf", "sheep", "win_rate_switch", "curriculum"],
        default=TrainConfig.mode,
    )
    _add_arg(parser, defaults, "--initial-training-role", choices=["wolf", "sheep"], default=TrainConfig.initial_training_role)
    _add_arg(parser, defaults, "--switch-interval", type=int, default=TrainConfig.switch_interval)
    _add_arg(parser, defaults, "--save-interval", type=int, default=TrainConfig.save_interval)
    _add_arg(parser, defaults, "--log-interval", type=int, default=TrainConfig.log_interval)
    _add_arg(parser, defaults, "--checkpoint-dir", default=TrainConfig.checkpoint_dir)
    _add_arg(parser, defaults, "--log-dir", default=TrainConfig.log_dir)
    _add_arg(parser, defaults, "--run-root", default=TrainConfig.run_root)
    _add_arg(parser, defaults, "--run-id", default=TrainConfig.run_id, help="Run id for isolated outputs. Use 'auto' for timestamp.")
    _add_arg(parser, defaults, "--no-run-dir", action="store_true", default=False, help="Write directly to checkpoint/log dirs without runs/<run_id>.")
    _add_arg(parser, defaults, "--resume", action="store_true", default=False, help="Append to an existing train.csv instead of rotating it.")
    _add_arg(parser, defaults, "--seed", type=int, default=TrainConfig.seed)
    _add_arg(parser, defaults, "--device", default=TrainConfig.device)

    _add_arg(parser, defaults, "--lr", type=float, default=PPOConfig.learning_rate)
    _add_arg(parser, defaults, "--gamma", type=float, default=PPOConfig.gamma)
    _add_arg(parser, defaults, "--gae-lambda", type=float, default=PPOConfig.gae_lambda)
    _add_arg(parser, defaults, "--ppo-epochs", type=int, default=PPOConfig.ppo_epochs)
    _add_arg(parser, defaults, "--minibatch-size", type=int, default=PPOConfig.minibatch_size)
    _add_arg(parser, defaults, "--clip-eps", type=float, default=PPOConfig.clip_eps)
    _add_arg(parser, defaults, "--entropy-coef", type=float, default=PPOConfig.entropy_coef)
    _add_arg(parser, defaults, "--value-coef", type=float, default=PPOConfig.value_coef)
    _add_arg(parser, defaults, "--value-clip-eps", type=float, default=PPOConfig.value_clip_eps)
    _add_arg(parser, defaults, "--value-huber-beta", type=float, default=PPOConfig.value_huber_beta)
    _add_arg(parser, defaults, "--max-grad-norm", type=float, default=PPOConfig.max_grad_norm)
    _add_arg(parser, defaults, "--target-kl", type=float, default=PPOConfig.target_kl)

    _add_arg(parser, defaults, "--d-model", type=int, default=ModelConfig.d_model)
    _add_arg(parser, defaults, "--n-head", type=int, default=ModelConfig.n_head)
    _add_arg(parser, defaults, "--n-layer", type=int, default=ModelConfig.n_layer)
    _add_arg(parser, defaults, "--ff-dim", type=int, default=ModelConfig.ff_dim)
    _add_arg(parser, defaults, "--dropout", type=float, default=ModelConfig.dropout)

    _add_arg(parser, defaults, "--max-episode-steps", type=int, default=EnvConfig.max_episode_steps)
    _add_arg(parser, defaults, "--obstacles", "--obstacle-count", type=int, default=EnvConfig.obstacle_count)
    _add_arg(parser, defaults, "--env-width", type=int, default=EnvConfig.width)
    _add_arg(parser, defaults, "--env-height", type=int, default=EnvConfig.height)
    _add_arg(parser, defaults, "--wolf-max-accel", type=float, default=EnvConfig.wolf_max_accel)
    _add_arg(parser, defaults, "--sheep-max-accel", type=float, default=EnvConfig.sheep_max_accel)
    _add_arg(parser, defaults, "--wolf-max-speed", type=float, default=EnvConfig.wolf_max_speed)
    _add_arg(parser, defaults, "--sheep-max-speed", type=float, default=EnvConfig.sheep_max_speed)
    _add_arg(parser, defaults, "--wolf-radius", type=float, default=EnvConfig.wolf_radius)
    _add_arg(parser, defaults, "--sheep-radius", type=float, default=EnvConfig.sheep_radius)
    _add_arg(parser, defaults, "--natural-speed-decay", type=float, default=EnvConfig.natural_speed_decay)
    _add_arg(parser, defaults, "--collision-bounce", type=float, default=EnvConfig.collision_bounce)
    _add_arg(parser, defaults, "--obstacle-radius-min", type=float, default=EnvConfig.obstacle_radius_min)
    _add_arg(parser, defaults, "--obstacle-radius-max", type=float, default=EnvConfig.obstacle_radius_max)
    _add_arg(parser, defaults, "--min-spawn-distance", type=float, default=EnvConfig.min_spawn_distance)
    _add_arg(parser, defaults, "--spawn-margin", type=float, default=EnvConfig.spawn_margin)

    _add_arg(parser, defaults, "--ray-count", type=int, default=ObsConfig.ray_count)
    _add_arg(parser, defaults, "--fov-sector-count", type=int, default=ObsConfig.fov_sector_count)
    _add_arg(parser, defaults, "--fov-samples-per-sector", type=int, default=ObsConfig.fov_samples_per_sector)
    _add_arg(parser, defaults, "--sensor-range", type=float, default=ObsConfig.sensor_range)
    _add_arg(parser, defaults, "--near-range", type=float, default=ObsConfig.near_range)
    _add_arg(parser, defaults, "--reference-episode-steps", type=float, default=ObsConfig.reference_episode_steps)
    _add_arg(parser, defaults, "--global-max-agent-speed", type=float, default=ObsConfig.global_max_agent_speed)
    _add_arg(parser, defaults, "--global-max-relative-speed", type=float, default=ObsConfig.global_max_relative_speed)

    _add_arg(parser, defaults, "--catch-reward", type=float, default=RewardConfig.catch_reward)
    _add_arg(parser, defaults, "--sheep-die-penalty", type=float, default=RewardConfig.sheep_die_penalty)
    _add_arg(parser, defaults, "--escape-reward", type=float, default=RewardConfig.escape_reward)
    _add_arg(parser, defaults, "--wolf-timeout-penalty", type=float, default=RewardConfig.wolf_timeout_penalty)
    _add_arg(parser, defaults, "--wolf-alive-penalty", type=float, default=RewardConfig.wolf_alive_penalty)
    _add_arg(parser, defaults, "--sheep-alive-reward", type=float, default=RewardConfig.sheep_alive_reward)
    _add_arg(parser, defaults, "--wolf-crash-penalty", type=float, default=RewardConfig.wolf_crash_penalty)
    _add_arg(parser, defaults, "--sheep-crash-penalty", type=float, default=RewardConfig.sheep_crash_penalty)
    _add_arg(parser, defaults, "--wolf-distance-coef", type=float, default=RewardConfig.wolf_distance_coef)
    _add_arg(parser, defaults, "--wolf-near-distance-coef", type=float, default=RewardConfig.wolf_near_distance_coef)
    _add_arg(parser, defaults, "--wolf-near-distance-range", type=float, default=RewardConfig.wolf_near_distance_range)
    _add_arg(parser, defaults, "--wolf-near-distance-power", type=float, default=RewardConfig.wolf_near_distance_power)
    _add_arg(parser, defaults, "--sheep-distance-coef", type=float, default=RewardConfig.sheep_distance_coef)
    _add_arg(parser, defaults, "--sheep-near-danger-coef", type=float, default=RewardConfig.sheep_near_danger_coef)
    _add_arg(parser, defaults, "--sheep-near-danger-range", type=float, default=RewardConfig.sheep_near_danger_range)
    _add_arg(parser, defaults, "--sheep-near-danger-power", type=float, default=RewardConfig.sheep_near_danger_power)
    _add_arg(parser, defaults, "--sheep-clearance-coef", type=float, default=RewardConfig.sheep_clearance_coef)
    _add_arg(parser, defaults, "--wolf-wall-stick-penalty", type=float, default=RewardConfig.wolf_wall_stick_penalty)
    _add_arg(parser, defaults, "--sheep-wall-stick-penalty", type=float, default=RewardConfig.sheep_wall_stick_penalty)
    _add_arg(parser, defaults, "--wall-stick-penalty-range", type=float, default=RewardConfig.wall_stick_penalty_range)
    _add_arg(parser, defaults, "--wall-stick-penalty-power", type=float, default=RewardConfig.wall_stick_penalty_power)

    _add_arg(parser, defaults, "--wolf", default=None, help="Optional wolf checkpoint to initialize from")
    _add_arg(parser, defaults, "--sheep", default=None, help="Optional sheep checkpoint to initialize from")
    _add_arg(
        parser,
        defaults,
        "--wolf-opponent-source",
        choices=["current", "rule", "random", "checkpoint", "pool", "mix"],
        default=TrainConfig.wolf_opponent_source,
    )
    _add_arg(
        parser,
        defaults,
        "--sheep-opponent-source",
        choices=["current", "rule", "random", "checkpoint", "pool", "mix"],
        default=TrainConfig.sheep_opponent_source,
    )
    _add_arg(parser, defaults, "--wolf-opponent-checkpoint", default=TrainConfig.wolf_opponent_checkpoint)
    _add_arg(parser, defaults, "--sheep-opponent-checkpoint", default=TrainConfig.sheep_opponent_checkpoint)
    _add_arg(parser, defaults, "--mix-current-ratio", type=float, default=TrainConfig.mix_current_ratio)
    _add_arg(parser, defaults, "--mix-pool-ratio", type=float, default=TrainConfig.mix_pool_ratio)
    _add_arg(parser, defaults, "--mix-rule-ratio", type=float, default=TrainConfig.mix_rule_ratio)
    _add_arg(parser, defaults, "--mix-random-ratio", type=float, default=TrainConfig.mix_random_ratio)
    _add_arg(parser, defaults, "--mix-checkpoint-ratio", type=float, default=TrainConfig.mix_checkpoint_ratio)
    _add_arg(parser, defaults, "--pool-max-size", type=int, default=TrainConfig.pool_max_size)
    _add_arg(parser, defaults, "--pool-refresh-interval", type=int, default=TrainConfig.pool_refresh_interval)
    _add_arg(parser, defaults, "--pool-current-run-only", action=argparse.BooleanOptionalAction, default=TrainConfig.pool_current_run_only)
    _add_arg(parser, defaults, "--save-inactive-roles", action=argparse.BooleanOptionalAction, default=TrainConfig.save_inactive_roles)
    _add_arg(
        parser,
        defaults,
        "--warmup-opponent-source",
        choices=["current", "rule", "random", "checkpoint", "pool", "mix"],
        default=TrainConfig.warmup_opponent_source,
    )
    _add_arg(parser, defaults, "--rule-noise", type=float, default=TrainConfig.rule_noise)
    _add_arg(parser, defaults, "--rule-avoidance-weight", type=float, default=TrainConfig.rule_avoidance_weight)
    _add_arg(parser, defaults, "--rule-chase-weight", type=float, default=TrainConfig.rule_chase_weight)
    _add_arg(parser, defaults, "--win-window", type=int, default=TrainConfig.win_window)
    _add_arg(parser, defaults, "--wolf-caught-threshold", type=float, default=TrainConfig.wolf_caught_threshold)
    _add_arg(parser, defaults, "--sheep-timeout-threshold", type=float, default=TrainConfig.sheep_timeout_threshold)
    _add_arg(parser, defaults, "--min-updates-before-switch", type=int, default=TrainConfig.min_updates_before_switch)
    _add_arg(parser, defaults, "--warmup-wolf-updates", type=int, default=TrainConfig.warmup_wolf_updates)
    _add_arg(parser, defaults, "--warmup-sheep-updates", type=int, default=TrainConfig.warmup_sheep_updates)
    _add_arg(parser, defaults, "--stop-file", default=None, help="Gracefully stop after an update when this file exists")
    return parser


def _argv_has_config_json(argv: List[str]) -> bool:
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--config-json", default=None)
    known, _unknown = probe.parse_known_args(argv)
    return bool(known.config_json)


def build_configs_from_args(
    args: argparse.Namespace,
) -> tuple[EnvConfig, ObsConfig, RewardConfig, ModelConfig, PPOConfig, TrainConfig, str | None, str | None, str | None]:
    if getattr(args, "config_json", None):
        env_cfg, obs_cfg, reward_cfg, model_cfg, ppo_cfg, train_cfg, wolf_checkpoint, sheep_checkpoint = load_config_json(
            args.config_json
        )
    else:
        env_cfg = EnvConfig()
        obs_cfg = ObsConfig()
        reward_cfg = RewardConfig()
        model_cfg = ModelConfig()
        ppo_cfg = PPOConfig()
        train_cfg = TrainConfig()
        wolf_checkpoint = None
        sheep_checkpoint = None

    wolf_checkpoint, sheep_checkpoint, stop_file = apply_arg_overrides(
        args,
        env_cfg,
        obs_cfg,
        reward_cfg,
        model_cfg,
        ppo_cfg,
        train_cfg,
        wolf_checkpoint,
        sheep_checkpoint,
    )
    resolve_runtime_seed(env_cfg, train_cfg)
    return env_cfg, obs_cfg, reward_cfg, model_cfg, ppo_cfg, train_cfg, wolf_checkpoint, sheep_checkpoint, stop_file


def _print_warnings(warnings: Iterable[str]) -> None:
    for warning in warnings:
        print(f"configuration warning: {warning}", file=sys.stderr)


def main(argv: Iterable[str] | None = None) -> None:
    mp.freeze_support()
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    args = build_arg_parser(defaults=not _argv_has_config_json(raw_argv)).parse_args(raw_argv)

    try:
        (
            env_cfg,
            obs_cfg,
            reward_cfg,
            model_cfg,
            ppo_cfg,
            train_cfg,
            wolf_checkpoint,
            sheep_checkpoint,
            stop_file,
        ) = build_configs_from_args(args)
        warnings = enforce_valid_configs(
            env_cfg,
            obs_cfg,
            reward_cfg,
            model_cfg,
            ppo_cfg,
            train_cfg,
            wolf_checkpoint,
            sheep_checkpoint,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"configuration error:\n{exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    _print_warnings(warnings)
    paths_prepared = False
    if args.dry_run_config or args.dump_effective_config:
        prepare_run_paths(train_cfg)
        paths_prepared = True
        data = effective_config_dict(
            env_cfg,
            obs_cfg,
            reward_cfg,
            model_cfg,
            ppo_cfg,
            train_cfg,
            wolf_checkpoint,
            sheep_checkpoint,
            stop_file,
        )
        if args.dump_effective_config:
            output = write_effective_config(args.dump_effective_config, data)
            print(f"wrote effective config to {output}", flush=True)
        if args.dry_run_config:
            print(json.dumps(data, indent=2, sort_keys=True, default=str), flush=True)
            return

    train(
        env_cfg,
        obs_cfg,
        reward_cfg,
        model_cfg,
        ppo_cfg,
        train_cfg,
        wolf_checkpoint,
        sheep_checkpoint,
        stop_file,
        paths_prepared=paths_prepared,
    )


if __name__ == "__main__":
    main()
