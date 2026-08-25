from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from wvs_ppo.config import EnvConfig, ObsConfig
from wvs_ppo.env.entities import Entity
from wvs_ppo.env.maps import obstacle_to_dict, point_to_xy
from wvs_ppo.env.physics import (
    action_to_accel,
    entities_collide,
    move_entity,
    resolve_circle_collision,
    swept_entities_collide,
)
from wvs_ppo.types import ACTION_DIM, ActionDict


class World:
    def __init__(self, cfg: EnvConfig, obs_cfg: ObsConfig):
        self.cfg = cfg
        self.obs_cfg = obs_cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.wolf: Entity | None = None
        self.sheep: Entity | None = None
        self.obstacles: List[Entity] = []
        self.last_accels: Dict[str, np.ndarray] = {
            "wolf": np.zeros(2, dtype=np.float32),
            "sheep": np.zeros(2, dtype=np.float32),
        }
        self.step_count = 0

    @property
    def diagonal(self) -> float:
        return float(math.sqrt(self.cfg.width**2 + self.cfg.height**2))

    @property
    def max_ray_distance(self) -> float:
        return float(max(self.cfg.width, self.cfg.height))

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        wolf_pos, sheep_pos = self._sample_agent_positions()
        self.wolf = Entity.create(
            wolf_pos[0],
            wolf_pos[1],
            self.cfg.wolf_radius,
            self.cfg.wolf_max_speed,
            (230, 60, 55),
            "wolf",
        )
        self.sheep = Entity.create(
            sheep_pos[0],
            sheep_pos[1],
            self.cfg.sheep_radius,
            self.cfg.sheep_max_speed,
            (60, 190, 95),
            "sheep",
        )
        manual_obstacles = self._manual_obstacles()
        self.obstacles = manual_obstacles if manual_obstacles is not None else self._sample_obstacles()
        self.last_accels = {
            "wolf": np.zeros(2, dtype=np.float32),
            "sheep": np.zeros(2, dtype=np.float32),
        }
        self.step_count = 0

    def _sample_agent_positions(self) -> Tuple[np.ndarray, np.ndarray]:
        manual_wolf = self._manual_agent_position(self.cfg.wolf_spawn, "wolf_spawn", self.cfg.wolf_radius)
        manual_sheep = self._manual_agent_position(self.cfg.sheep_spawn, "sheep_spawn", self.cfg.sheep_radius)
        manual_obstacles = self._manual_obstacle_specs()
        if manual_wolf is not None and not self._position_clear_of_obstacles(
            manual_wolf,
            self.cfg.wolf_radius,
            manual_obstacles,
        ):
            raise ValueError("wolf_spawn overlaps a manual obstacle")
        if manual_sheep is not None and not self._position_clear_of_obstacles(
            manual_sheep,
            self.cfg.sheep_radius,
            manual_obstacles,
        ):
            raise ValueError("sheep_spawn overlaps a manual obstacle")
        if manual_wolf is not None and manual_sheep is not None:
            min_distance = float(self.cfg.wolf_radius + self.cfg.sheep_radius)
            if float(np.linalg.norm(manual_wolf - manual_sheep)) <= min_distance:
                raise ValueError("wolf_spawn and sheep_spawn overlap")
            return manual_wolf, manual_sheep

        margin = float(self.cfg.spawn_margin)
        for _ in range(10_000):
            wolf = manual_wolf.copy() if manual_wolf is not None else self._random_spawn(margin)
            sheep = manual_sheep.copy() if manual_sheep is not None else self._random_spawn(margin)
            if not self._position_clear_of_obstacles(wolf, self.cfg.wolf_radius, manual_obstacles):
                continue
            if not self._position_clear_of_obstacles(sheep, self.cfg.sheep_radius, manual_obstacles):
                continue
            if float(np.linalg.norm(wolf - sheep)) >= self.cfg.min_spawn_distance:
                return wolf, sheep
        raise RuntimeError("Failed to sample non-overlapping wolf/sheep positions")

    def _manual_agent_position(self, value: object, label: str, radius: float) -> np.ndarray | None:
        if value is None:
            return None
        x, y = point_to_xy(value, label)
        radius = float(radius)
        if x < radius or x > float(self.cfg.width) - radius or y < radius or y > float(self.cfg.height) - radius:
            raise ValueError(f"{label} must be inside the arena with room for its radius")
        return np.array([x, y], dtype=np.float32)

    def _random_spawn(self, margin: float) -> np.ndarray:
        return np.array(
            [
                self.rng.uniform(margin, self.cfg.width - margin),
                self.rng.uniform(margin, self.cfg.height - margin),
            ],
            dtype=np.float32,
        )

    def _manual_obstacle_specs(self) -> List[Tuple[np.ndarray, float]]:
        if self.cfg.manual_obstacles is None:
            return []
        specs: List[Tuple[np.ndarray, float]] = []
        for idx, raw_obstacle in enumerate(self.cfg.manual_obstacles):
            obstacle = obstacle_to_dict(raw_obstacle, f"manual_obstacles[{idx}]")
            radius = float(obstacle["radius"])
            if radius <= 0.0:
                raise ValueError(f"manual_obstacles[{idx}] radius must be > 0")
            pos = np.array([float(obstacle["x"]), float(obstacle["y"])], dtype=np.float32)
            if (
                pos[0] < radius
                or pos[0] > float(self.cfg.width) - radius
                or pos[1] < radius
                or pos[1] > float(self.cfg.height) - radius
            ):
                raise ValueError(f"manual_obstacles[{idx}] must be inside the arena")
            if any(float(np.linalg.norm(pos - other_pos)) <= radius + other_radius for other_pos, other_radius in specs):
                raise ValueError(f"manual_obstacles[{idx}] overlaps another manual obstacle")
            specs.append((pos, radius))
        return specs

    @staticmethod
    def _position_clear_of_obstacles(position: np.ndarray, radius: float, obstacles: List[Tuple[np.ndarray, float]]) -> bool:
        return all(
            float(np.linalg.norm(position - obstacle_pos)) > float(radius) + obstacle_radius
            for obstacle_pos, obstacle_radius in obstacles
        )

    def _sample_obstacles(self) -> List[Entity]:
        obstacles: List[Entity] = []
        assert self.wolf is not None and self.sheep is not None
        for idx in range(int(self.cfg.obstacle_count)):
            for _ in range(10_000):
                radius = float(self.rng.uniform(self.cfg.obstacle_radius_min, self.cfg.obstacle_radius_max))
                pos = np.array(
                    [
                        self.rng.uniform(radius, self.cfg.width - radius),
                        self.rng.uniform(radius, self.cfg.height - radius),
                    ],
                    dtype=np.float32,
                )
                if float(np.linalg.norm(pos - self.wolf.pos)) <= radius + self.wolf.radius + 20.0:
                    continue
                if float(np.linalg.norm(pos - self.sheep.pos)) <= radius + self.sheep.radius + 20.0:
                    continue
                if any(float(np.linalg.norm(pos - obs.pos)) <= radius + obs.radius + 8.0 for obs in obstacles):
                    continue
                obstacles.append(Entity.create(pos[0], pos[1], radius, 0.0, (135, 135, 135), f"obstacle_{idx}"))
                break
        return obstacles

    def _manual_obstacles(self) -> List[Entity] | None:
        raw_obstacles = self.cfg.manual_obstacles
        if raw_obstacles is None:
            return None
        obstacles: List[Entity] = []
        assert self.wolf is not None and self.sheep is not None
        for idx, (pos, radius) in enumerate(self._manual_obstacle_specs()):
            if float(np.linalg.norm(pos - self.wolf.pos)) <= radius + self.wolf.radius:
                raise ValueError(f"manual_obstacles[{idx}] overlaps wolf_spawn")
            if float(np.linalg.norm(pos - self.sheep.pos)) <= radius + self.sheep.radius:
                raise ValueError(f"manual_obstacles[{idx}] overlaps sheep_spawn")
            obstacles.append(Entity.create(pos[0], pos[1], radius, 0.0, (135, 135, 135), f"obstacle_{idx}"))
        return obstacles

    def distance(self) -> float:
        assert self.wolf is not None and self.sheep is not None
        return float(np.linalg.norm(self.sheep.pos - self.wolf.pos))

    def step(self, actions: ActionDict) -> Dict[str, bool | float]:
        assert self.wolf is not None and self.sheep is not None
        prev_wolf_pos = self.wolf.pos.copy()
        prev_sheep_pos = self.sheep.pos.copy()
        zero_action = np.zeros(ACTION_DIM, dtype=np.float32)
        wolf_accel = action_to_accel(actions.get("wolf", zero_action), self.cfg.wolf_max_accel)
        sheep_accel = action_to_accel(actions.get("sheep", zero_action), self.cfg.sheep_max_accel)
        self.last_accels["wolf"] = wolf_accel / max(1e-6, float(self.cfg.wolf_max_accel))
        self.last_accels["sheep"] = sheep_accel / max(1e-6, float(self.cfg.sheep_max_accel))

        wolf_crashed, wolf_crash_speed = move_entity(self.wolf, wolf_accel, self.cfg)
        sheep_crashed, sheep_crash_speed = move_entity(self.sheep, sheep_accel, self.cfg)
        self.step_count += 1

        for obstacle in self.obstacles:
            wolf_obstacle_crashed, wolf_obstacle_speed = resolve_circle_collision(self.wolf, obstacle, self.cfg)
            sheep_obstacle_crashed, sheep_obstacle_speed = resolve_circle_collision(self.sheep, obstacle, self.cfg)
            wolf_crashed = wolf_obstacle_crashed or wolf_crashed
            sheep_crashed = sheep_obstacle_crashed or sheep_crashed
            wolf_crash_speed += wolf_obstacle_speed
            sheep_crash_speed += sheep_obstacle_speed
        caught = entities_collide(self.wolf, self.sheep) or swept_entities_collide(
            prev_wolf_pos,
            self.wolf.pos,
            self.wolf.radius,
            prev_sheep_pos,
            self.sheep.pos,
            self.sheep.radius,
        )

        return {
            "wolf_crashed": bool(wolf_crashed),
            "sheep_crashed": bool(sheep_crashed),
            "wolf_crash_speed": float(wolf_crash_speed),
            "sheep_crash_speed": float(sheep_crash_speed),
            "caught": bool(caught),
        }

    def cast_rays(
        self,
        position: np.ndarray,
        num_rays: int | None = None,
        max_distance: float | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if num_rays is None:
            num_rays = self.obs_cfg.ray_count
        distances: List[float] = []
        hit_types: List[int] = []
        angles = np.linspace(0.0, 2.0 * math.pi, int(num_rays), endpoint=False)

        for angle in angles:
            direction = np.array([math.cos(float(angle)), math.sin(float(angle))], dtype=np.float32)
            min_dist, hit_type = self._cast_ray(position, direction, max_distance)
            distances.append(float(min_dist))
            hit_types.append(hit_type)

        return np.asarray(distances, dtype=np.float32), np.asarray(hit_types, dtype=np.int64)

    def _cast_ray(
        self,
        position: np.ndarray,
        direction: np.ndarray,
        max_distance: float | None = None,
    ) -> Tuple[float, int]:
        min_dist = float(max_distance if max_distance is not None else self.max_ray_distance)
        hit_type = 0

        for obstacle in self.obstacles:
            if float(np.linalg.norm(position - obstacle.pos)) <= obstacle.radius:
                return 0.0, 2

        if direction[0] < -1e-6:
            d = -float(position[0]) / float(direction[0])
            if d < min_dist:
                min_dist = d
                hit_type = 1
        elif direction[0] > 1e-6:
            d = (float(self.cfg.width) - float(position[0])) / float(direction[0])
            if d < min_dist:
                min_dist = d
                hit_type = 1

        if direction[1] < -1e-6:
            d = -float(position[1]) / float(direction[1])
            if d < min_dist:
                min_dist = d
                hit_type = 1
        elif direction[1] > 1e-6:
            d = (float(self.cfg.height) - float(position[1])) / float(direction[1])
            if d < min_dist:
                min_dist = d
                hit_type = 1

        for obstacle in self.obstacles:
            offset = obstacle.pos - position
            t_ca = float(np.dot(offset, direction))
            if t_ca < 0.0:
                continue
            d2 = float(np.dot(offset, offset)) - t_ca**2
            if d2 > obstacle.radius**2:
                continue
            thc = math.sqrt(max(0.0, obstacle.radius**2 - d2))
            t0 = t_ca - thc
            if 0.0 < t0 < min_dist:
                min_dist = t0
                hit_type = 2

        return float(min_dist), int(hit_type)

    def fov_occupancy(self, position: np.ndarray, obs_cfg: ObsConfig) -> List[Dict[str, float]]:
        sectors = max(1, int(obs_cfg.fov_sector_count))
        samples = max(1, int(obs_cfg.fov_samples_per_sector))
        sensor_range = max(1e-6, float(obs_cfg.sensor_range))
        sector_width = 2.0 * math.pi / float(sectors)
        sample_offsets = np.linspace(-0.5, 0.5, samples, endpoint=True) * sector_width
        results: List[Dict[str, float]] = []
        for sector_idx in range(sectors):
            center = 2.0 * math.pi * sector_idx / float(sectors)
            distances: List[float] = []
            hit_types: List[int] = []
            for offset in sample_offsets:
                angle = center + float(offset)
                direction = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
                distance, hit_type = self._cast_ray(position, direction, sensor_range)
                distances.append(float(distance))
                hit_types.append(int(hit_type))
            hit_array = np.asarray(hit_types, dtype=np.int64)
            results.append(
                {
                    "nearest": float(np.clip(min(distances) / sensor_range, 0.0, 1.0)),
                    "occupancy": float(np.mean(hit_array != 0)),
                    "boundary": float(np.mean(hit_array == 1)),
                    "obstacle": float(np.mean(hit_array == 2)),
                }
            )
        return results

    def min_clearance_norm(self, role: str) -> float:
        entity = self.wolf if role == "wolf" else self.sheep
        assert entity is not None
        sensor_range = max(1.0, float(self.obs_cfg.sensor_range))
        distances, _ = self.cast_rays(entity.pos, max_distance=sensor_range)
        return float(np.min(distances) / sensor_range)

    def wall_clearance(self, role: str) -> float:
        entity = self.wolf if role == "wolf" else self.sheep
        assert entity is not None
        x = float(entity.pos[0])
        y = float(entity.pos[1])
        radius = float(entity.radius)
        clearance = min(
            x - radius,
            float(self.cfg.width) - radius - x,
            y - radius,
            float(self.cfg.height) - radius - y,
        )
        return float(max(0.0, clearance))

    def render_state(self) -> Dict[str, object]:
        assert self.wolf is not None and self.sheep is not None
        wolf_ray_distances, wolf_ray_hit_types = self.cast_rays(self.wolf.pos)
        sheep_ray_distances, sheep_ray_hit_types = self.cast_rays(self.sheep.pos)
        return {
            "wolf": self.wolf.copy(),
            "sheep": self.sheep.copy(),
            "obstacles": [obs.copy() for obs in self.obstacles],
            "step_count": self.step_count,
            "rays": {
                "wolf": {
                    "distances": wolf_ray_distances.copy(),
                    "hit_types": wolf_ray_hit_types.copy(),
                },
                "sheep": {
                    "distances": sheep_ray_distances.copy(),
                    "hit_types": sheep_ray_hit_types.copy(),
                },
            },
        }
