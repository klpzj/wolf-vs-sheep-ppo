from __future__ import annotations

from typing import Dict

from wvs_ppo.config import RewardConfig
from wvs_ppo.types import Role


def _near_catch_potential(distance: float, catch_radius: float, near_range: float, power: float) -> float:
    if near_range <= 1e-8:
        return 0.0
    gap = max(0.0, float(distance) - float(catch_radius))
    closeness = max(0.0, min(1.0, 1.0 - gap / float(near_range)))
    return float(closeness ** max(1.0, float(power)))


def _wall_stick_potential(clearance: float, penalty_range: float, power: float) -> float:
    if penalty_range <= 1e-8:
        return 0.0
    closeness = max(0.0, min(1.0, 1.0 - float(clearance) / float(penalty_range)))
    return float(closeness ** max(1.0, float(power)))


def compute_rewards(events: Dict[str, float | bool | str], cfg: RewardConfig) -> Dict[Role, float]:
    prev_dist = float(events["prev_norm_dist"])
    next_dist = float(events["next_norm_dist"])
    prev_raw_dist = float(events.get("prev_dist", prev_dist))
    next_raw_dist = float(events.get("next_dist", next_dist))
    catch_radius = float(events.get("catch_radius", 0.0))
    prev_clearance = float(events.get("prev_sheep_clearance", 0.0))
    next_clearance = float(events.get("next_sheep_clearance", 0.0))
    next_wolf_wall_clearance = float(events.get("next_wolf_wall_clearance", float("inf")))
    next_sheep_wall_clearance = float(events.get("next_sheep_wall_clearance", float("inf")))

    caught = bool(events.get("caught", False))
    timeout = bool(events.get("timeout", False))
    wolf_crashed = bool(events.get("wolf_crashed", False))
    sheep_crashed = bool(events.get("sheep_crashed", False))
    wolf_crash_speed = float(events.get("wolf_crash_speed", 1.0 if wolf_crashed else 0.0))
    sheep_crash_speed = float(events.get("sheep_crash_speed", 1.0 if sheep_crashed else 0.0))

    wolf_reward = float(cfg.wolf_alive_penalty)
    sheep_reward = float(cfg.sheep_alive_reward)

    wolf_reward += float(cfg.wolf_distance_coef) * (prev_dist - next_dist)
    if catch_radius > 0.0:
        prev_near = _near_catch_potential(
            prev_raw_dist,
            catch_radius,
            float(cfg.wolf_near_distance_range),
            float(cfg.wolf_near_distance_power),
        )
        next_near = _near_catch_potential(
            next_raw_dist,
            catch_radius,
            float(cfg.wolf_near_distance_range),
            float(cfg.wolf_near_distance_power),
        )
        wolf_reward += float(cfg.wolf_near_distance_coef) * (next_near - prev_near)
    sheep_reward += float(cfg.sheep_distance_coef) * (next_dist - prev_dist)
    if catch_radius > 0.0:
        prev_danger = _near_catch_potential(
            prev_raw_dist,
            catch_radius,
            float(cfg.sheep_near_danger_range),
            float(cfg.sheep_near_danger_power),
        )
        next_danger = _near_catch_potential(
            next_raw_dist,
            catch_radius,
            float(cfg.sheep_near_danger_range),
            float(cfg.sheep_near_danger_power),
        )
        sheep_reward += float(cfg.sheep_near_danger_coef) * (prev_danger - next_danger)
    sheep_reward += float(cfg.sheep_clearance_coef) * (next_clearance - prev_clearance)

    wolf_reward += float(cfg.wolf_wall_stick_penalty) * _wall_stick_potential(
        next_wolf_wall_clearance,
        float(cfg.wall_stick_penalty_range),
        float(cfg.wall_stick_penalty_power),
    )
    sheep_reward += float(cfg.sheep_wall_stick_penalty) * _wall_stick_potential(
        next_sheep_wall_clearance,
        float(cfg.wall_stick_penalty_range),
        float(cfg.wall_stick_penalty_power),
    )

    if wolf_crashed:
        wolf_reward += float(cfg.wolf_crash_penalty) * max(0.0, wolf_crash_speed)
    if sheep_crashed:
        sheep_reward += float(cfg.sheep_crash_penalty) * max(0.0, sheep_crash_speed)

    if caught:
        wolf_reward += float(cfg.catch_reward)
        sheep_reward += float(cfg.sheep_die_penalty)
    elif timeout:
        wolf_reward += float(cfg.wolf_timeout_penalty)
        sheep_reward += float(cfg.escape_reward)

    return {"wolf": float(wolf_reward), "sheep": float(sheep_reward)}
