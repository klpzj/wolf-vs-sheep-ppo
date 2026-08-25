from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from wvs_ppo.config import EnvConfig


def point_to_xy(value: object, label: str) -> tuple[float, float]:
    if isinstance(value, dict):
        if "x" not in value or "y" not in value:
            raise ValueError(f"{label} must include x and y")
        return float(value["x"]), float(value["y"])
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return float(value[0]), float(value[1])
    raise ValueError(f"{label} must be [x, y] or {{'x': x, 'y': y}}")


def obstacle_to_dict(value: object, label: str) -> dict[str, float]:
    if isinstance(value, dict):
        if "x" not in value or "y" not in value:
            raise ValueError(f"{label} must include x and y")
        radius_key = "radius" if "radius" in value else "r"
        if radius_key not in value:
            raise ValueError(f"{label} must include radius")
        radius = float(value[radius_key])
        return {"x": float(value["x"]), "y": float(value["y"]), "radius": radius}
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return {"x": float(value[0]), "y": float(value[1]), "radius": float(value[2])}
    raise ValueError(f"{label} must be [x, y, radius] or {{'x': x, 'y': y, 'radius': r}}")


def apply_manual_map(env_cfg: EnvConfig, data: dict[str, Any]) -> EnvConfig:
    source = data.get("EnvConfig", data)
    if not isinstance(source, dict):
        raise ValueError("map JSON must be an object or contain an EnvConfig object")

    names = {field.name for field in fields(EnvConfig)}
    updates = {**env_cfg.__dict__}
    for key, value in source.items():
        if key in names and key not in {"wolf_spawn", "sheep_spawn", "manual_obstacles"}:
            updates[key] = value

    if "wolf_spawn" in source:
        updates["wolf_spawn"] = list(point_to_xy(source["wolf_spawn"], "wolf_spawn"))
    if "sheep_spawn" in source:
        updates["sheep_spawn"] = list(point_to_xy(source["sheep_spawn"], "sheep_spawn"))

    obstacle_value = source.get("manual_obstacles", source.get("obstacles"))
    if obstacle_value is not None:
        if not isinstance(obstacle_value, list):
            raise ValueError("manual obstacles must be a list")
        obstacles = [obstacle_to_dict(item, f"obstacles[{idx}]") for idx, item in enumerate(obstacle_value)]
        updates["manual_obstacles"] = obstacles
        updates["obstacle_count"] = len(obstacles)

    return EnvConfig(**updates)


def load_manual_map(path: str | Path, env_cfg: EnvConfig | None = None) -> EnvConfig:
    map_path = Path(path).expanduser()
    with map_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError("map JSON root must be an object")
    return apply_manual_map(env_cfg or EnvConfig(), data)
