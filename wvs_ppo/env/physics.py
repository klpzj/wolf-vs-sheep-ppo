from __future__ import annotations

import numpy as np

from wvs_ppo.config import EnvConfig
from wvs_ppo.env.entities import Entity


def _collision_bounce(cfg: EnvConfig) -> float:
    return float(np.clip(float(getattr(cfg, "collision_bounce", 0.0)), 0.0, 1.0))


def action_to_accel(action: object, max_accel: float) -> np.ndarray:
    vec = np.asarray(action, dtype=np.float32).reshape(-1)
    if vec.size < 2:
        vec = np.zeros(2, dtype=np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=-1.0)
    vec = vec[:2].astype(np.float32, copy=False)
    norm = float(np.linalg.norm(vec))
    if norm > 1.0 and norm > 1e-8:
        vec = vec / norm
    return vec * float(max_accel)


def _reflect_axis_position(pos: float, vel: float, low: float, high: float, bounce: float) -> tuple[float, float, bool, float]:
    if low >= high:
        return float(low), 0.0, bool(pos <= low or pos >= high), float(vel) ** 2

    if bounce <= 1e-8:
        if pos <= low:
            crash_speed_sq = float(vel) ** 2 if vel < 0.0 else 0.0
            return float(low), 0.0 if vel < 0.0 else float(vel), True, crash_speed_sq
        if pos >= high:
            crash_speed_sq = float(vel) ** 2 if vel > 0.0 else 0.0
            return float(high), 0.0 if vel > 0.0 else float(vel), True, crash_speed_sq
        return float(pos), float(vel), False, 0.0

    hit_boundary = False
    crash_speed_sq = 0.0
    reflected_pos = float(pos)
    reflected_vel = float(vel)

    for _ in range(8):
        if reflected_pos < low:
            hit_boundary = True
            if reflected_vel < 0.0:
                crash_speed_sq += reflected_vel**2
                reflected_vel = -reflected_vel * bounce
            reflected_pos = low + (low - reflected_pos)
        elif reflected_pos > high:
            hit_boundary = True
            if reflected_vel > 0.0:
                crash_speed_sq += reflected_vel**2
                reflected_vel = -reflected_vel * bounce
            reflected_pos = high - (reflected_pos - high)
        else:
            break
    else:
        span = high - low
        offset = (reflected_pos - low) % (2.0 * span)
        reflected_pos = low + (offset if offset <= span else 2.0 * span - offset)
        reflected_vel = float(np.clip(reflected_vel, -abs(vel), abs(vel)))

    if reflected_pos <= low:
        reflected_pos = low
        if reflected_vel < 0.0:
            crash_speed_sq += reflected_vel**2
            reflected_vel = -reflected_vel * bounce
        hit_boundary = True
    elif reflected_pos >= high:
        reflected_pos = high
        if reflected_vel > 0.0:
            crash_speed_sq += reflected_vel**2
            reflected_vel = -reflected_vel * bounce
        hit_boundary = True

    return float(reflected_pos), float(reflected_vel), bool(hit_boundary), float(crash_speed_sq)


def move_entity(entity: Entity, accel: np.ndarray, cfg: EnvConfig, dt: float = 1.0) -> tuple[bool, float]:
    entity.vel = entity.vel * (1.0 - float(cfg.natural_speed_decay))
    entity.vel = entity.vel + np.asarray(accel, dtype=np.float32) * dt

    speed = float(np.linalg.norm(entity.vel))
    if speed > entity.max_speed and speed > 1e-8:
        entity.vel = entity.vel / speed * entity.max_speed

    entity.pos = entity.pos + entity.vel * dt

    hit_boundary = False
    boundary_radial_speed_sq = 0.0
    min_x = entity.radius
    max_x = float(cfg.width) - entity.radius
    min_y = entity.radius
    max_y = float(cfg.height) - entity.radius

    bounce = _collision_bounce(cfg)
    pos_x, vel_x, hit_x, speed_x_sq = _reflect_axis_position(
        float(entity.pos[0]),
        float(entity.vel[0]),
        min_x,
        max_x,
        bounce,
    )
    pos_y, vel_y, hit_y, speed_y_sq = _reflect_axis_position(
        float(entity.pos[1]),
        float(entity.vel[1]),
        min_y,
        max_y,
        bounce,
    )
    entity.pos[0] = pos_x
    entity.pos[1] = pos_y
    entity.vel[0] = vel_x
    entity.vel[1] = vel_y
    hit_boundary = hit_x or hit_y
    boundary_radial_speed_sq = speed_x_sq + speed_y_sq

    return hit_boundary, float(boundary_radial_speed_sq**0.5)


def entities_collide(a: Entity, b: Entity) -> bool:
    return float(np.linalg.norm(a.pos - b.pos)) <= (a.radius + b.radius)


def swept_entities_collide(
    a_start: np.ndarray,
    a_end: np.ndarray,
    a_radius: float,
    b_start: np.ndarray,
    b_end: np.ndarray,
    b_radius: float,
) -> bool:
    rel_start = np.asarray(b_start, dtype=np.float32) - np.asarray(a_start, dtype=np.float32)
    rel_end = np.asarray(b_end, dtype=np.float32) - np.asarray(a_end, dtype=np.float32)
    rel_delta = rel_end - rel_start
    radius_sum = float(a_radius) + float(b_radius)
    delta_norm_sq = float(np.dot(rel_delta, rel_delta))
    if delta_norm_sq <= 1e-8:
        min_dist = float(np.linalg.norm(rel_start))
    else:
        t = float(np.clip(-float(np.dot(rel_start, rel_delta)) / delta_norm_sq, 0.0, 1.0))
        min_dist = float(np.linalg.norm(rel_start + t * rel_delta))
    return min_dist <= radius_sum


def resolve_circle_collision(entity: Entity, obstacle: Entity, cfg: EnvConfig) -> tuple[bool, float]:
    diff = entity.pos - obstacle.pos
    dist = float(np.linalg.norm(diff))
    min_dist = entity.radius + obstacle.radius
    if dist >= min_dist:
        return False, 0.0

    if dist < 1e-8:
        diff = np.array([1.0, 0.0], dtype=np.float32)
        dist = 1.0

    normal = diff / dist
    # Radial speed into the obstacle surface drives the collision penalty.
    velocity_towards_obstacle = float(np.dot(entity.vel, normal))
    radial_speed = max(0.0, -velocity_towards_obstacle)
    entity.pos = entity.pos + normal * (min_dist - dist)

    if velocity_towards_obstacle < 0.0:
        entity.vel = entity.vel - (1.0 + _collision_bounce(cfg)) * velocity_towards_obstacle * normal
    return True, float(radial_speed)
