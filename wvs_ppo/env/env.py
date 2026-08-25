from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from wvs_ppo.config import EnvConfig, ObsConfig, RewardConfig
from wvs_ppo.env.observations import build_observations
from wvs_ppo.env.rewards import compute_rewards
from wvs_ppo.env.world import World
from wvs_ppo.types import ACTION_DIM, ActionDict, Role


class WolfVsSheepPPOEnv:
    def __init__(
        self,
        env_config: EnvConfig | None = None,
        reward_config: RewardConfig | None = None,
        obs_config: ObsConfig | None = None,
        seed: int | None = None,
    ):
        self.env_config = env_config or EnvConfig()
        if seed is not None:
            self.env_config = EnvConfig(**{**self.env_config.__dict__, "seed": int(seed)})
        self.reward_config = reward_config or RewardConfig()
        self.obs_config = obs_config or ObsConfig()
        self.world = World(self.env_config, self.obs_config)
        self.action_dim = ACTION_DIM
        self.action_shape = (ACTION_DIM,)
        self.observation_shape = (self.obs_config.token_count, self.obs_config.token_feature_dim)
        self._last_obs: Dict[Role, np.ndarray] | None = None

    def reset(self, seed: int | None = None) -> Dict[Role, np.ndarray]:
        self.world.reset(seed=seed)
        self._last_obs = build_observations(self.world, self.env_config, self.obs_config)
        return {role: obs.copy() for role, obs in self._last_obs.items()}

    def step(self, actions: ActionDict) -> Tuple[Dict[Role, np.ndarray], Dict[Role, float], bool, Dict[str, object]]:
        prev_distance = self.world.distance()
        prev_sheep_clearance = self.world.min_clearance_norm("sheep")
        events = self.world.step(actions)
        next_distance = self.world.distance()
        next_sheep_clearance = self.world.min_clearance_norm("sheep")
        next_wolf_wall_clearance = self.world.wall_clearance("wolf")
        next_sheep_wall_clearance = self.world.wall_clearance("sheep")

        timeout = self.world.step_count >= int(self.env_config.max_episode_steps)
        caught = bool(events["caught"])
        done = bool(caught or timeout)

        if caught:
            result = "caught"
        elif timeout:
            result = "timeout"
        elif events["wolf_crashed"] and events["sheep_crashed"]:
            result = "both_crashed"
        elif events["wolf_crashed"]:
            result = "wolf_crashed"
        elif events["sheep_crashed"]:
            result = "sheep_crashed"
        else:
            result = "running"

        reward_events: Dict[str, float | bool | str] = {
            "prev_norm_dist": prev_distance / self.world.diagonal,
            "next_norm_dist": next_distance / self.world.diagonal,
            "prev_dist": prev_distance,
            "next_dist": next_distance,
            "catch_radius": float(self.env_config.wolf_radius + self.env_config.sheep_radius),
            "prev_sheep_clearance": prev_sheep_clearance,
            "next_sheep_clearance": next_sheep_clearance,
            "next_wolf_wall_clearance": next_wolf_wall_clearance,
            "next_sheep_wall_clearance": next_sheep_wall_clearance,
            "wolf_crashed": bool(events["wolf_crashed"]),
            "sheep_crashed": bool(events["sheep_crashed"]),
            "wolf_crash_speed": float(events.get("wolf_crash_speed", 0.0)),
            "sheep_crash_speed": float(events.get("sheep_crash_speed", 0.0)),
            "caught": caught,
            "timeout": bool(timeout),
            "result": result,
        }
        rewards = compute_rewards(reward_events, self.reward_config)
        obs = build_observations(self.world, self.env_config, self.obs_config)
        self._last_obs = obs
        info: Dict[str, object] = {
            "result": result,
            "caught": caught,
            "timeout": bool(timeout),
            "wolf_crashed": bool(events["wolf_crashed"]),
            "sheep_crashed": bool(events["sheep_crashed"]),
            "wolf_crash_speed": float(events.get("wolf_crash_speed", 0.0)),
            "sheep_crash_speed": float(events.get("sheep_crash_speed", 0.0)),
            "step_count": int(self.world.step_count),
            "distance": float(next_distance),
            "wolf_wall_clearance": float(next_wolf_wall_clearance),
            "sheep_wall_clearance": float(next_sheep_wall_clearance),
        }
        return {role: value.copy() for role, value in obs.items()}, rewards, done, info

    def render_state(self) -> Dict[str, object]:
        return self.world.render_state()
