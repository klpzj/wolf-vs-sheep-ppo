from __future__ import annotations

from dataclasses import asdict
import math
from typing import Mapping, Protocol

import numpy as np

from wvs_ppo.config import EnvConfig, ObsConfig, RewardConfig
from wvs_ppo.env import WolfVsSheepPPOEnv
from wvs_ppo.env.vector_env import _native_stats_to_infos
from wvs_ppo.native import require_native_backend
from wvs_ppo.types import ACTION_DIM, ActionDict, Role


class GameEnvAdapter(Protocol):
    observation_shape: tuple[int, int]

    def reset(self, seed: int | None = None) -> dict[Role, np.ndarray]:
        ...

    def step(self, actions: ActionDict) -> tuple[dict[Role, np.ndarray], dict[Role, float], bool, dict[str, object]]:
        ...

    def render_state(self) -> Mapping[str, object]:
        ...

    def close(self) -> None:
        ...


def _action_vec(value: object) -> np.ndarray:
    vec = np.asarray(value, dtype=np.float32).reshape(-1)
    result = np.zeros(ACTION_DIM, dtype=np.float32)
    result[: min(ACTION_DIM, vec.size)] = vec[:ACTION_DIM]
    norm = float(np.linalg.norm(result))
    if norm > 1.0:
        result /= norm
    return result


class PythonEnvAdapter:
    def __init__(self, env_cfg: EnvConfig, reward_cfg: RewardConfig, obs_cfg: ObsConfig, seed: int):
        self.env = WolfVsSheepPPOEnv(env_cfg, reward_cfg, obs_cfg, seed=seed)
        self.observation_shape = tuple(self.env.observation_shape)

    def reset(self, seed: int | None = None) -> dict[Role, np.ndarray]:
        return self.env.reset(seed=seed)

    def step(self, actions: ActionDict) -> tuple[dict[Role, np.ndarray], dict[Role, float], bool, dict[str, object]]:
        return self.env.step(actions)

    def render_state(self) -> Mapping[str, object]:
        return self.env.render_state()

    def close(self) -> None:
        return None


class CppEnvAdapter:
    def __init__(
        self,
        env_cfg: EnvConfig,
        reward_cfg: RewardConfig,
        obs_cfg: ObsConfig,
        seed: int,
        native_env_threads: int = 1,
    ):
        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        backend = require_native_backend()
        self.env = backend.BatchedWolfSheepEnv(
            num_envs=1,
            env_config=asdict(env_cfg),
            obs_config=asdict(obs_cfg),
            reward_config=asdict(reward_cfg),
            seed=int(seed),
            auto_reset=False,
            thread_count=max(1, int(native_env_threads)),
        )
        self.observation_shape = (int(obs_cfg.token_count), int(obs_cfg.token_feature_dim))

    def reset(self, seed: int | None = None) -> dict[Role, np.ndarray]:
        obs = np.asarray(self.env.reset(seed), dtype=np.float32)
        return {"wolf": obs[0, 0].copy(), "sheep": obs[0, 1].copy()}

    def step(self, actions: ActionDict) -> tuple[dict[Role, np.ndarray], dict[Role, float], bool, dict[str, object]]:
        action_array = np.zeros((1, 2, ACTION_DIM), dtype=np.float32)
        action_array[0, 0] = _action_vec(actions.get("wolf"))
        action_array[0, 1] = _action_vec(actions.get("sheep"))
        obs, rewards, terminated, truncated, stats = self.env.step(action_array)
        obs_array = np.asarray(obs, dtype=np.float32)
        rewards_array = np.asarray(rewards, dtype=np.float32)
        done = bool(np.asarray(terminated)[0] or np.asarray(truncated)[0])
        info = _native_stats_to_infos(stats)[0]
        return (
            {"wolf": obs_array[0, 0].copy(), "sheep": obs_array[0, 1].copy()},
            {"wolf": float(rewards_array[0, 0]), "sheep": float(rewards_array[0, 1])},
            done,
            info,
        )

    def render_state(self) -> Mapping[str, object]:
        state = self.env.render_state(0)
        if "wolf" in state and "sheep" in state and "obstacles" in state:
            return state
        return self._render_state_from_get_state()

    def close(self) -> None:
        return None

    def _render_state_from_get_state(self) -> Mapping[str, object]:
        state = self.env.get_state(0)
        obstacles = [
            {
                "pos": [float(item["x"]), float(item["y"])],
                "radius": float(item["radius"]),
            }
            for item in state.get("obstacles", [])
        ]
        wolf = {
            "pos": [float(item) for item in state["wolf_pos"]],
            "vel": [float(item) for item in state["wolf_vel"]],
            "radius": float(self.env_cfg.wolf_radius),
            "max_speed": float(self.env_cfg.wolf_max_speed),
            "name": "wolf",
        }
        sheep = {
            "pos": [float(item) for item in state["sheep_pos"]],
            "vel": [float(item) for item in state["sheep_vel"]],
            "radius": float(self.env_cfg.sheep_radius),
            "max_speed": float(self.env_cfg.sheep_max_speed),
            "name": "sheep",
        }
        return {
            "backend": "cpp",
            "step_count": int(state.get("step_count", 0)),
            "wolf": wolf,
            "sheep": sheep,
            "obstacles": obstacles,
            "rays": {
                "wolf": _rays_for_pos(wolf["pos"], self.env_cfg, self.obs_cfg, obstacles),
                "sheep": _rays_for_pos(sheep["pos"], self.env_cfg, self.obs_cfg, obstacles),
            },
        }


def make_game_env_adapter(
    backend: str,
    env_cfg: EnvConfig,
    reward_cfg: RewardConfig,
    obs_cfg: ObsConfig,
    seed: int,
    native_env_threads: int = 1,
) -> GameEnvAdapter:
    backend_name = str(backend or "python").lower()
    if backend_name == "python":
        return PythonEnvAdapter(env_cfg, reward_cfg, obs_cfg, seed)
    if backend_name in {"cpp", "native"}:
        return CppEnvAdapter(env_cfg, reward_cfg, obs_cfg, seed, native_env_threads=native_env_threads)
    raise ValueError(f"Unknown game backend: {backend}")


def _rays_for_pos(
    pos: object,
    env_cfg: EnvConfig,
    obs_cfg: ObsConfig,
    obstacles: list[Mapping[str, object]],
) -> dict[str, object]:
    ray_count = max(1, int(obs_cfg.ray_count))
    sensor_range = max(1.0, float(obs_cfg.sensor_range))
    origin = np.asarray(pos, dtype=np.float32).reshape(-1)
    x = float(origin[0]) if origin.size > 0 else 0.0
    y = float(origin[1]) if origin.size > 1 else 0.0
    distances: list[float] = []
    hit_types: list[int] = []
    for idx in range(ray_count):
        angle = 2.0 * math.pi * idx / ray_count
        distance, hit_type = _cast_ray(x, y, math.cos(angle), math.sin(angle), env_cfg, obstacles, sensor_range)
        distances.append(distance)
        hit_types.append(hit_type)
    return {"distances": distances, "hit_types": hit_types}


def _cast_ray(
    pos_x: float,
    pos_y: float,
    dir_x: float,
    dir_y: float,
    env_cfg: EnvConfig,
    obstacles: list[Mapping[str, object]],
    max_distance: float,
) -> tuple[float, int]:
    min_dist = float(max_distance)
    hit_type = 0

    for obstacle in obstacles:
        ox, oy = np.asarray(obstacle.get("pos", [0.0, 0.0]), dtype=np.float32).reshape(-1)[:2]
        radius = float(obstacle.get("radius", 1.0))
        if math.hypot(pos_x - float(ox), pos_y - float(oy)) <= radius:
            return 0.0, 2

    if dir_x < -1e-6:
        d = -pos_x / dir_x
        if d < min_dist:
            min_dist = d
            hit_type = 1
    elif dir_x > 1e-6:
        d = (float(env_cfg.width) - pos_x) / dir_x
        if d < min_dist:
            min_dist = d
            hit_type = 1

    if dir_y < -1e-6:
        d = -pos_y / dir_y
        if d < min_dist:
            min_dist = d
            hit_type = 1
    elif dir_y > 1e-6:
        d = (float(env_cfg.height) - pos_y) / dir_y
        if d < min_dist:
            min_dist = d
            hit_type = 1

    for obstacle in obstacles:
        obstacle_pos = np.asarray(obstacle.get("pos", [0.0, 0.0]), dtype=np.float32).reshape(-1)
        ox = float(obstacle_pos[0]) if obstacle_pos.size > 0 else 0.0
        oy = float(obstacle_pos[1]) if obstacle_pos.size > 1 else 0.0
        radius = float(obstacle.get("radius", 1.0))
        offset_x = ox - pos_x
        offset_y = oy - pos_y
        t_ca = offset_x * dir_x + offset_y * dir_y
        if t_ca < 0.0:
            continue
        d2 = offset_x * offset_x + offset_y * offset_y - t_ca * t_ca
        radius_sq = radius * radius
        if d2 > radius_sq:
            continue
        thc = math.sqrt(max(0.0, radius_sq - d2))
        t0 = t_ca - thc
        if 0.0 < t0 < min_dist:
            min_dist = t0
            hit_type = 2
    return float(min_dist), int(hit_type)
