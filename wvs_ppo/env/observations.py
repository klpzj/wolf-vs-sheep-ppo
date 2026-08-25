from __future__ import annotations

import math
from typing import Dict

import numpy as np

from wvs_ppo.config import EnvConfig, ObsConfig
from wvs_ppo.env.entities import Entity
from wvs_ppo.env.world import World
from wvs_ppo.types import Role

SELF_TOKEN = 0
OPPONENT_TOKEN = 1
TIME_TOKEN = 2
RAY_TOKEN = 3
FOV_TOKEN = 4


def _safe_norm(value: float, scale: float) -> float:
    return float(value) / max(1e-6, float(scale))


def _clip_unit(value: float) -> float:
    return float(np.clip(value, -1.0, 1.0))


def build_observation(world: World, role: Role, env_cfg: EnvConfig, obs_cfg: ObsConfig) -> np.ndarray:
    assert world.wolf is not None and world.sheep is not None
    self_entity: Entity = world.wolf if role == "wolf" else world.sheep
    opponent: Entity = world.sheep if role == "wolf" else world.wolf

    catch_radius = float(env_cfg.wolf_radius + env_cfg.sheep_radius)
    agent_speed_norm = float(obs_cfg.global_max_agent_speed)
    relative_speed_norm = float(obs_cfg.global_max_relative_speed)
    near_range = float(obs_cfg.near_range)
    sensor_range = float(obs_cfg.sensor_range)
    role_sign = 1.0 if role == "wolf" else -1.0
    last_accel = world.last_accels.get(role, np.zeros(2, dtype=np.float32))
    self_token = np.array(
        [
            SELF_TOKEN,
            _clip_unit(_safe_norm(float(self_entity.vel[0]), agent_speed_norm)),
            _clip_unit(_safe_norm(float(self_entity.vel[1]), agent_speed_norm)),
            _clip_unit(_safe_norm(float(np.linalg.norm(self_entity.vel)), agent_speed_norm)),
            _clip_unit(_safe_norm(float(self_entity.radius), catch_radius)),
            _clip_unit(float(last_accel[0])),
            _clip_unit(float(last_accel[1])),
            role_sign,
        ],
        dtype=np.float32,
    )

    rel = opponent.pos - self_entity.pos
    rel_vel = opponent.vel - self_entity.vel
    dist = float(np.linalg.norm(rel))
    direction = rel / dist if dist > 1e-8 else np.zeros(2, dtype=np.float32)
    catch_gap = max(0.0, dist - catch_radius)
    closing_speed = -float(np.dot(rel_vel, direction))
    opponent_token = np.array(
        [
            OPPONENT_TOKEN,
            _clip_unit(_safe_norm(float(rel[0]), near_range)),
            _clip_unit(_safe_norm(float(rel[1]), near_range)),
            float(np.clip(_safe_norm(dist, near_range), 0.0, 1.0)),
            float(np.clip(_safe_norm(catch_gap, near_range), 0.0, 1.0)),
            _clip_unit(_safe_norm(float(rel_vel[0]), relative_speed_norm)),
            _clip_unit(_safe_norm(float(rel_vel[1]), relative_speed_norm)),
            _clip_unit(_safe_norm(closing_speed, relative_speed_norm)),
        ],
        dtype=np.float32,
    )

    elapsed = float(world.step_count)
    limit = float(env_cfg.max_episode_steps)
    reference_steps = float(obs_cfg.reference_episode_steps)
    remaining = max(0.0, limit - elapsed)
    time_token = np.array(
        [
            TIME_TOKEN,
            float(np.clip(_safe_norm(elapsed, reference_steps), 0.0, 2.0)),
            float(np.clip(_safe_norm(remaining, reference_steps), 0.0, 2.0)),
            float(np.clip(_safe_norm(limit, reference_steps), 0.0, 2.0)),
            float(np.clip(_safe_norm(elapsed, limit), 0.0, 1.0)),
            float(np.clip(_safe_norm(remaining, limit), 0.0, 1.0)),
            0.0,
            0.0,
        ],
        dtype=np.float32,
    )

    distances, hit_types = world.cast_rays(self_entity.pos, obs_cfg.ray_count, max_distance=sensor_range)
    ray_tokens = []
    for idx, (distance, hit_type) in enumerate(zip(distances, hit_types)):
        angle = 2.0 * math.pi * idx / float(obs_cfg.ray_count)
        distance_norm = float(np.clip(_safe_norm(float(distance), sensor_range), 0.0, 1.0))
        hit_boundary = 1.0 if int(hit_type) == 1 else 0.0
        hit_obstacle = 1.0 if int(hit_type) == 2 else 0.0
        ray_tokens.append(
            np.array(
                [
                    RAY_TOKEN,
                    math.cos(angle),
                    math.sin(angle),
                    distance_norm,
                    max(hit_boundary, hit_obstacle),
                    hit_boundary,
                    hit_obstacle,
                    0.0,
                ],
                dtype=np.float32,
            )
        )
    fov_tokens = []
    for idx, sector in enumerate(world.fov_occupancy(self_entity.pos, obs_cfg)):
        angle = 2.0 * math.pi * idx / float(obs_cfg.fov_sector_count)
        fov_tokens.append(
            np.array(
                [
                    FOV_TOKEN,
                    math.cos(angle),
                    math.sin(angle),
                    float(sector["nearest"]),
                    float(sector["occupancy"]),
                    float(sector["boundary"]),
                    float(sector["obstacle"]),
                    0.0,
                ],
                dtype=np.float32,
            )
        )

    tokens = np.vstack(
        [
            self_token,
            opponent_token,
            time_token,
            np.asarray(ray_tokens, dtype=np.float32),
            np.asarray(fov_tokens, dtype=np.float32),
        ]
    )
    if tokens.shape != (obs_cfg.token_count, obs_cfg.token_feature_dim):
        raise RuntimeError(f"Unexpected observation shape: {tokens.shape}")
    return tokens.astype(np.float32, copy=False)


def build_observations(world: World, env_cfg: EnvConfig, obs_cfg: ObsConfig) -> Dict[Role, np.ndarray]:
    return {
        "wolf": build_observation(world, "wolf", env_cfg, obs_cfg),
        "sheep": build_observation(world, "sheep", env_cfg, obs_cfg),
    }
