from __future__ import annotations

from dataclasses import asdict
from typing import Any, Literal

import numpy as np

from wvs_ppo.config import EnvConfig, ObsConfig, RewardConfig
from wvs_ppo.env.env import WolfVsSheepPPOEnv
from wvs_ppo.native import require_native_backend
from wvs_ppo.selfplay.policies import random_action_batch, rule_action_batch
from wvs_ppo.types import ACTION_DIM, Role

try:
    import gymnasium as gym
    from gymnasium import spaces
    from gymnasium.envs.registration import register, registry
except ImportError as exc:  # pragma: no cover - exercised only without the optional gym extra.
    gym = None
    spaces = None
    register = None
    registry = None
    _GYM_IMPORT_ERROR = exc
else:
    _GYM_IMPORT_ERROR = None


OpponentSource = Literal["rule", "random", "zero"]


def _require_gymnasium() -> None:
    if gym is None or spaces is None:
        raise RuntimeError("Gymnasium is not installed. Install with `pip install -e .[gym]`.") from _GYM_IMPORT_ERROR


def _role_index(role: Role) -> int:
    return 0 if role == "wolf" else 1


def _opponent_role(role: Role) -> Role:
    return "sheep" if role == "wolf" else "wolf"


def _coerce_action(action: Any) -> np.ndarray:
    vec = np.asarray(action, dtype=np.float32).reshape(-1)
    if vec.size < ACTION_DIM:
        result = np.zeros(ACTION_DIM, dtype=np.float32)
        result[: vec.size] = vec
        return result
    return vec[:ACTION_DIM].astype(np.float32, copy=False)


if gym is not None:
    _BaseGymEnv = gym.Env[np.ndarray, np.ndarray]
else:  # pragma: no cover
    _BaseGymEnv = object


class WolfVsSheepGymEnv(_BaseGymEnv):
    """Standard single-agent Gymnasium wrapper around the wolf-vs-sheep env.

    The underlying project is multi-agent. This wrapper controls one role and
    supplies the opponent action through a rule/random/zero policy so that
    Gymnasium tools can use a normal Box observation, Box action, and scalar
    reward contract.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        env_config: EnvConfig | dict[str, Any] | None = None,
        reward_config: RewardConfig | dict[str, Any] | None = None,
        obs_config: ObsConfig | dict[str, Any] | None = None,
        *,
        role: Role = "wolf",
        opponent_source: OpponentSource = "rule",
        backend: str = "python",
        seed: int | None = None,
    ):
        _require_gymnasium()
        if role not in ("wolf", "sheep"):
            raise ValueError("role must be 'wolf' or 'sheep'")
        if opponent_source not in ("rule", "random", "zero"):
            raise ValueError("opponent_source must be 'rule', 'random', or 'zero'")
        self.env_config = env_config if isinstance(env_config, EnvConfig) else EnvConfig(**(env_config or {}))
        self.reward_config = reward_config if isinstance(reward_config, RewardConfig) else RewardConfig(**(reward_config or {}))
        self.obs_config = obs_config if isinstance(obs_config, ObsConfig) else ObsConfig(**(obs_config or {}))
        self.role: Role = role
        self.opponent_role: Role = _opponent_role(role)
        self.opponent_source: OpponentSource = opponent_source
        self.backend_name = str(backend).lower()
        self.seed_value = int(self.env_config.seed if seed is None else seed)
        self.rng = np.random.default_rng(self.seed_value)
        self._done = False
        self._last_obs_by_role: dict[Role, np.ndarray] | None = None

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-10.0,
            high=10.0,
            shape=(self.obs_config.token_count, self.obs_config.token_feature_dim),
            dtype=np.float32,
        )

        if self.backend_name in {"cpp", "native"}:
            backend_module = require_native_backend()
            self._native_env = backend_module.BatchedWolfSheepEnv(
                num_envs=1,
                env_config=asdict(self.env_config),
                obs_config=asdict(self.obs_config),
                reward_config=asdict(self.reward_config),
                seed=self.seed_value,
                auto_reset=False,
                thread_count=1,
            )
            self._python_env = None
        elif self.backend_name == "python":
            self._python_env = WolfVsSheepPPOEnv(self.env_config, self.reward_config, self.obs_config, seed=self.seed_value)
            self._native_env = None
        else:
            raise ValueError(f"Unknown Gym backend: {backend}")

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.seed_value = int(seed)
            self.rng = np.random.default_rng(self.seed_value)
        if self._native_env is not None:
            obs = np.asarray(self._native_env.reset(self.seed_value if seed is not None else None), dtype=np.float32)
            self._last_obs_by_role = {"wolf": obs[0, 0].copy(), "sheep": obs[0, 1].copy()}
        else:
            assert self._python_env is not None
            self._last_obs_by_role = self._python_env.reset(seed=seed)
        self._done = False
        return self._last_obs_by_role[self.role].astype(np.float32, copy=True), {}

    def step(self, action: Any):
        if self._done:
            raise RuntimeError("step() called after terminal transition; call reset() first")
        if self._last_obs_by_role is None:
            raise RuntimeError("step() called before reset()")

        role_action = _coerce_action(action)
        opponent_action = self._opponent_action()

        if self.role == "wolf":
            wolf_action = role_action
            sheep_action = opponent_action
        else:
            wolf_action = opponent_action
            sheep_action = role_action

        if self._native_env is not None:
            actions = np.zeros((1, 2, ACTION_DIM), dtype=np.float32)
            actions[0, 0] = wolf_action
            actions[0, 1] = sheep_action
            obs, rewards, terminated, truncated, stats = self._native_env.step(actions)
            obs = np.asarray(obs, dtype=np.float32)
            rewards = np.asarray(rewards, dtype=np.float32)
            self._last_obs_by_role = {"wolf": obs[0, 0].copy(), "sheep": obs[0, 1].copy()}
            is_terminated = bool(terminated[0])
            is_truncated = bool(truncated[0])
            info = {key: np.asarray(value)[0].item() for key, value in stats.items()}
        else:
            assert self._python_env is not None
            next_obs, rewards_dict, done, info = self._python_env.step({"wolf": wolf_action, "sheep": sheep_action})
            self._last_obs_by_role = next_obs
            rewards = np.array([[float(rewards_dict["wolf"]), float(rewards_dict["sheep"])]], dtype=np.float32)
            is_terminated = bool(info.get("caught", False))
            is_truncated = bool(info.get("timeout", False))
            done = bool(done)
            if done and not (is_terminated or is_truncated):
                is_terminated = True

        self._done = bool(is_terminated or is_truncated)
        reward = float(rewards[0, _role_index(self.role)])
        info = dict(info)
        info["role"] = self.role
        info["opponent_role"] = self.opponent_role
        info["opponent_source"] = self.opponent_source
        info["opponent_reward"] = float(rewards[0, _role_index(self.opponent_role)])
        info["rewards"] = {"wolf": float(rewards[0, 0]), "sheep": float(rewards[0, 1])}
        return (
            self._last_obs_by_role[self.role].astype(np.float32, copy=True),
            reward,
            bool(is_terminated),
            bool(is_truncated),
            info,
        )

    def _opponent_action(self) -> np.ndarray:
        assert self._last_obs_by_role is not None
        if self.opponent_source == "zero":
            return np.zeros(ACTION_DIM, dtype=np.float32)
        if self.opponent_source == "random":
            return random_action_batch(1, self.rng)[0]
        return rule_action_batch(self._last_obs_by_role[self.opponent_role][None, ...], self.opponent_role, self.rng, noise=0.0)[0]

    def close(self) -> None:
        return None


GYM_ENV_IDS = ("WolfVsSheepWolf-v0", "WolfVsSheepSheep-v0", "WolfVsSheep-v0")


def register_gym_envs() -> tuple[str, ...]:
    _require_gymnasium()
    specs = {
        "WolfVsSheepWolf-v0": {"role": "wolf"},
        "WolfVsSheepSheep-v0": {"role": "sheep"},
        "WolfVsSheep-v0": {"role": "wolf"},
    }
    for env_id, kwargs in specs.items():
        if env_id in registry:
            continue
        register(
            id=env_id,
            entry_point="wvs_ppo.env.gym_env:WolfVsSheepGymEnv",
            kwargs=kwargs,
        )
    return GYM_ENV_IDS
