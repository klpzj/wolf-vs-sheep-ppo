from __future__ import annotations

import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import torch

from wvs_ppo.rl import PPOAgent
from wvs_ppo.types import ACTION_DIM, Role

POLICY_SOURCES = ("current", "rule", "random", "checkpoint", "pool", "mix")
MIXABLE_SOURCES = ("current", "pool", "rule", "random", "checkpoint")

def random_action_batch(batch_size: int, rng: np.random.Generator) -> np.ndarray:
    actions = rng.normal(size=(int(batch_size), ACTION_DIM)).astype(np.float32)
    norms = np.linalg.norm(actions, axis=1, keepdims=True)
    actions = actions / np.maximum(1.0, norms)
    magnitudes = np.sqrt(rng.random((int(batch_size), 1), dtype=np.float32))
    return (actions * magnitudes).astype(np.float32, copy=False)


def rule_action_batch(
    obs_batch: np.ndarray,
    role: Role,
    rng: np.random.Generator,
    noise: float = 0.05,
    avoidance_weight: float = 1.0,
    chase_weight: float = 1.0,
) -> np.ndarray:
    obs_batch = np.asarray(obs_batch, dtype=np.float32)
    batch_size = int(obs_batch.shape[0])
    if batch_size <= 0:
        return np.zeros((0, ACTION_DIM), dtype=np.float32)

    rel = obs_batch[:, 1, 1:3].astype(np.float32, copy=False)
    desired = -rel if role == "sheep" else rel
    desired_norm = np.linalg.norm(desired, axis=1, keepdims=True)
    desired = desired / np.maximum(desired_norm, 1e-8)
    desired = np.where(desired_norm > 1e-8, desired, 0.0).astype(np.float32, copy=False)

    ray_mask = np.isclose(obs_batch[:, :, 0], 3.0)
    fov_mask = np.isclose(obs_batch[:, :, 0], 4.0)
    directions = obs_batch[:, :, 1:3].astype(np.float32, copy=False)
    proximity = 1.0 - np.clip(obs_batch[:, :, 3:4], 0.0, 1.0)
    ray_weight = (obs_batch[:, :, 4:5] * proximity) * ray_mask[:, :, None]
    fov_weight = (obs_batch[:, :, 4:5] * proximity) * fov_mask[:, :, None]
    avoid = -np.sum(directions * (ray_weight + fov_weight), axis=1, dtype=np.float32)

    actions = float(chase_weight) * desired + float(avoidance_weight) * avoid
    action_norm = np.linalg.norm(actions, axis=1, keepdims=True)
    actions = actions / np.maximum(1.0, action_norm)
    actions = actions.astype(np.float32, copy=False)

    if float(noise) > 0.0:
        random_mask = rng.random(batch_size) < float(noise)
        if np.any(random_mask):
            actions[random_mask] = random_action_batch(int(np.count_nonzero(random_mask)), rng)
    return actions


def _rule_action_single(obs: np.ndarray, role: Role, avoidance_weight: float, chase_weight: float) -> np.ndarray:
    rel = obs[1, 1:3].astype(np.float32)
    if role == "sheep":
        desired = -rel
    else:
        desired = rel
    norm = float(np.linalg.norm(desired))
    if norm > 1e-8:
        desired = desired / norm

    avoid = np.zeros(2, dtype=np.float32)
    ray_tokens = obs[np.isclose(obs[:, 0], 3.0)]
    for token in ray_tokens:
        direction = token[1:3].astype(np.float32)
        hit_any = float(token[4])
        proximity = 1.0 - float(np.clip(token[3], 0.0, 1.0))
        avoid -= direction * hit_any * proximity
    fov_tokens = obs[np.isclose(obs[:, 0], 4.0)]
    for token in fov_tokens:
        direction = token[1:3].astype(np.float32)
        occupancy = float(token[4])
        proximity = 1.0 - float(np.clip(token[3], 0.0, 1.0))
        avoid -= direction * occupancy * proximity
    action = chase_weight * desired + avoidance_weight * avoid
    action_norm = float(np.linalg.norm(action))
    if action_norm > 1e-8:
        action = action / max(1.0, action_norm)
    return action.astype(np.float32, copy=False)


class CheckpointAgentCache:
    def __init__(self, device: str):
        self.device = device
        self._agents: Dict[Path, PPOAgent] = {}

    def get(self, path: str | Path | None) -> PPOAgent | None:
        if not path:
            return None
        p = Path(path)
        if not p.exists():
            return None
        resolved = p.resolve()
        if resolved not in self._agents:
            self._agents[resolved] = PPOAgent.from_checkpoint(resolved, device=self.device, load_optimizer=False)
        return self._agents[resolved]


class CheckpointPool:
    def __init__(
        self,
        checkpoint_dir: str | Path,
        max_size: int = 20,
        run_id: str | None = None,
        current_run_only: bool = True,
        config_hash: str | None = None,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.max_size = int(max_size)
        self.run_id = run_id or None
        self.current_run_only = bool(current_run_only)
        self.config_hash = config_hash or None
        self.paths: Dict[Role, List[Path]] = {"wolf": [], "sheep": []}
        self.refresh()

    def refresh(self) -> None:
        for role in ("wolf", "sheep"):
            role_dir = self.checkpoint_dir / role
            paths = sorted(role_dir.glob(f"{role}_ppo_update_*.pt"))
            filtered = [path for path in paths if self._eligible(path, role)]
            self.paths[role] = filtered[-self.max_size :]

    @staticmethod
    def _sidecar_path(path: Path) -> Path:
        return path.with_suffix(".json")

    def _metadata(self, path: Path) -> Dict[str, Any]:
        sidecar = self._sidecar_path(path)
        if sidecar.exists():
            try:
                return json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return {}
        try:
            payload = torch.load(path, map_location="cpu")
        except (OSError, RuntimeError, ValueError, pickle.UnpicklingError):
            return {}
        metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
        return metadata if isinstance(metadata, dict) else {}

    def _eligible(self, path: Path, role: Role) -> bool:
        metadata = self._metadata(path)
        if not metadata:
            return False
        if str(metadata.get("role", role)) != role:
            return False
        if not bool(metadata.get("eligible_for_pool", True)):
            return False
        if int(metadata.get("trained_updates", 0)) <= 0:
            return False
        if self.current_run_only and self.run_id and metadata.get("run_id") != self.run_id:
            return False
        if self.config_hash and metadata.get("config_hash") != self.config_hash:
            return False
        return True

    def sample(self, role: Role, rng: np.random.Generator) -> Path | None:
        paths = self.paths.get(role, [])
        if not paths:
            return None
        return paths[int(rng.integers(0, len(paths)))]


class OpponentSelector:
    def __init__(
        self,
        num_envs: int,
        rng: np.random.Generator,
        checkpoint_pool: CheckpointPool,
        checkpoint_cache: CheckpointAgentCache,
        mix_ratios: Dict[str, float],
        fixed_checkpoints: Dict[Role, str | None],
        rule_noise: float,
        rule_avoidance_weight: float,
        rule_chase_weight: float,
    ):
        self.num_envs = int(num_envs)
        self.rng = rng
        self.pool = checkpoint_pool
        self.cache = checkpoint_cache
        self.mix_ratios = mix_ratios
        self.fixed_checkpoints = fixed_checkpoints
        self.rule_noise = float(rule_noise)
        self.rule_avoidance_weight = float(rule_avoidance_weight)
        self.rule_chase_weight = float(rule_chase_weight)
        self.env_sources: Dict[Role, List[str | None]] = {
            "wolf": [None] * self.num_envs,
            "sheep": [None] * self.num_envs,
        }
        self.env_paths: Dict[Role, List[Path | None]] = {
            "wolf": [None] * self.num_envs,
            "sheep": [None] * self.num_envs,
        }

    def reset_sources(self) -> None:
        for role in ("wolf", "sheep"):
            self.env_sources[role] = [None] * self.num_envs
            self.env_paths[role] = [None] * self.num_envs

    def resample_done(self, role: Role, done: np.ndarray, source_config: str) -> None:
        for idx, is_done in enumerate(done):
            if bool(is_done):
                self.env_sources[role][idx] = None
                self.env_paths[role][idx] = None
                self._ensure_env_source(role, idx, source_config)

    def ensure_sources(self, role: Role, source_config: str) -> None:
        for idx in range(self.num_envs):
            self._ensure_env_source(role, idx, source_config)

    def _ensure_env_source(self, role: Role, env_idx: int, source_config: str) -> None:
        source = self.env_sources[role][env_idx]
        if source is not None and (source_config == "mix" or source == source_config):
            return
        source = self._resolve_source(role, source_config)
        if source == "pool":
            path = self.pool.sample(role, self.rng)
            if path is None:
                source = "current"
                self.env_paths[role][env_idx] = None
            else:
                self.env_paths[role][env_idx] = path
        elif source == "checkpoint":
            fixed = self.fixed_checkpoints.get(role)
            if fixed:
                self.env_paths[role][env_idx] = Path(fixed)
            else:
                source = "current"
                self.env_paths[role][env_idx] = None
        else:
            self.env_paths[role][env_idx] = None
        self.env_sources[role][env_idx] = source

    def _resolve_source(self, role: Role, source_config: str) -> str:
        if source_config != "mix":
            return source_config
        names = list(MIXABLE_SOURCES)
        weights = np.array([max(0.0, float(self.mix_ratios.get(name, 0.0))) for name in names], dtype=np.float64)
        if weights.sum() <= 1e-12:
            return "current"
        weights = weights / weights.sum()
        return names[int(self.rng.choice(len(names), p=weights))]

    def act(
        self,
        role: Role,
        obs_batch: np.ndarray,
        current_agent: PPOAgent,
        source_config: str,
        force_current: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, Counter, str]:
        if force_current:
            actions, logp, values = current_agent.act_batch(obs_batch, deterministic=False)
            return actions, logp, values, Counter({"current": len(actions)}), "current"

        self.ensure_sources(role, source_config)
        if source_config in {"current", "rule", "random"} and all(source == source_config for source in self.env_sources[role]):
            if source_config == "current":
                actions, logp, values = current_agent.act_batch(obs_batch, deterministic=False)
            elif source_config == "rule":
                actions = rule_action_batch(
                    obs_batch,
                    role,
                    self.rng,
                    self.rule_noise,
                    self.rule_avoidance_weight,
                    self.rule_chase_weight,
                )
                logp = np.zeros(self.num_envs, dtype=np.float32)
                values = np.zeros(self.num_envs, dtype=np.float32)
            else:
                actions = random_action_batch(self.num_envs, self.rng)
                logp = np.zeros(self.num_envs, dtype=np.float32)
                values = np.zeros(self.num_envs, dtype=np.float32)
            return actions, logp, values, Counter({source_config: self.num_envs}), f"{source_config}:{self.num_envs}"

        actions = np.zeros((self.num_envs, ACTION_DIM), dtype=np.float32)
        logp = np.zeros(self.num_envs, dtype=np.float32)
        values = np.zeros(self.num_envs, dtype=np.float32)
        counts: Counter = Counter()

        for source in MIXABLE_SOURCES:
            indices = [idx for idx, item in enumerate(self.env_sources[role]) if item == source]
            if not indices:
                continue
            counts[source] += len(indices)
            source_obs = obs_batch[indices]
            if source == "current":
                a, lp, v = current_agent.act_batch(source_obs, deterministic=False)
            elif source == "rule":
                a = rule_action_batch(
                    source_obs,
                    role,
                    self.rng,
                    self.rule_noise,
                    self.rule_avoidance_weight,
                    self.rule_chase_weight,
                )
                lp = np.zeros(len(indices), dtype=np.float32)
                v = np.zeros(len(indices), dtype=np.float32)
            elif source == "random":
                a = random_action_batch(len(indices), self.rng)
                lp = np.zeros(len(indices), dtype=np.float32)
                v = np.zeros(len(indices), dtype=np.float32)
            elif source == "checkpoint":
                agent = self.cache.get(self.fixed_checkpoints.get(role))
                if agent is None:
                    a, lp, v = current_agent.act_batch(source_obs, deterministic=False)
                    counts["current_fallback"] += len(indices)
                else:
                    a, lp, v = agent.act_batch(source_obs, deterministic=False)
            elif source == "pool":
                a, lp, v = self._act_pool(role, indices, obs_batch, current_agent)
            else:
                a, lp, v = current_agent.act_batch(source_obs, deterministic=False)
            actions[indices] = a
            logp[indices] = lp
            values[indices] = v

        summary = self._source_summary(role)
        return actions, logp, values, counts, summary

    def _act_pool(
        self,
        role: Role,
        indices: Sequence[int],
        obs_batch: np.ndarray,
        current_agent: PPOAgent,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        actions = np.zeros((len(indices), ACTION_DIM), dtype=np.float32)
        logp = np.zeros(len(indices), dtype=np.float32)
        values = np.zeros(len(indices), dtype=np.float32)
        by_path: Dict[Path | None, List[int]] = {}
        for local_idx, env_idx in enumerate(indices):
            path = self.env_paths[role][env_idx]
            by_path.setdefault(path, []).append(local_idx)

        for path, local_indices in by_path.items():
            obs_indices = [indices[local_idx] for local_idx in local_indices]
            agent = self.cache.get(path)
            if agent is None:
                a, lp, v = current_agent.act_batch(obs_batch[obs_indices], deterministic=False)
            else:
                a, lp, v = agent.act_batch(obs_batch[obs_indices], deterministic=False)
            actions[local_indices] = a
            logp[local_indices] = lp
            values[local_indices] = v
        return actions, logp, values

    def _source_summary(self, role: Role) -> str:
        counts = Counter(source or "none" for source in self.env_sources[role])
        return ",".join(f"{name}:{count}" for name, count in sorted(counts.items()))

    def checkpoint_summary(self, role: Role, limit: int = 2) -> str:
        paths = [str(path) for path in self.env_paths[role] if path is not None]
        if not paths:
            return ""
        unique = sorted(set(paths))
        suffix = "" if len(unique) <= limit else f",+{len(unique) - limit}"
        return ",".join(unique[:limit]) + suffix
