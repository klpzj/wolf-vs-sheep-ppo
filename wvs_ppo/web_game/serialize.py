from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np


def _finite_float(value: object, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if np.isfinite(result) else default


def _float_list(values: object, expected: int | None = None) -> list[float]:
    if values is None:
        return [0.0] * int(expected or 0)
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    if expected is not None and array.size < expected:
        padded = np.zeros(int(expected), dtype=np.float32)
        padded[: array.size] = array
        array = padded
    if expected is not None:
        array = array[:expected]
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    return [float(item) for item in array.tolist()]


def _entity_to_json(entity: object) -> dict[str, object]:
    if isinstance(entity, Mapping):
        pos = entity.get("pos")
        vel = entity.get("vel")
        radius = entity.get("radius", 1.0)
        max_speed = entity.get("max_speed", 0.0)
        name = entity.get("name", "")
    else:
        pos = getattr(entity, "pos", None)
        vel = getattr(entity, "vel", None)
        radius = getattr(entity, "radius", 1.0)
        max_speed = getattr(entity, "max_speed", 0.0)
        name = getattr(entity, "name", "")
    return {
        "pos": _float_list(pos, 2),
        "vel": _float_list(vel, 2),
        "radius": _finite_float(radius, 1.0),
        "max_speed": _finite_float(max_speed, 0.0),
        "name": str(name or ""),
    }


def _obstacle_to_json(obstacle: object) -> dict[str, object]:
    if isinstance(obstacle, Mapping):
        if "pos" in obstacle:
            pos = obstacle.get("pos")
        else:
            pos = [obstacle.get("x", 0.0), obstacle.get("y", 0.0)]
        radius = obstacle.get("radius", obstacle.get("r", 1.0))
    else:
        pos = getattr(obstacle, "pos", None)
        radius = getattr(obstacle, "radius", 1.0)
    return {"pos": _float_list(pos, 2), "radius": _finite_float(radius, 1.0)}


def _ray_role_to_json(ray_info: object) -> dict[str, object]:
    if not isinstance(ray_info, Mapping):
        return {"distances": [], "hit_types": []}
    distances = ray_info.get("distances", [])
    hit_types = ray_info.get("hit_types", [])
    distance_array = np.asarray(distances, dtype=np.float32).reshape(-1)
    distance_array = np.nan_to_num(distance_array, nan=0.0, posinf=0.0, neginf=0.0)
    hit_array = np.asarray(hit_types, dtype=np.int32).reshape(-1)
    return {
        "distances": [float(item) for item in distance_array.tolist()],
        "hit_types": [int(item) for item in hit_array.tolist()],
    }


def render_state_to_json(render_state: Mapping[str, object], width: int, height: int) -> dict[str, object]:
    obstacles = render_state.get("obstacles", [])
    if not isinstance(obstacles, Iterable) or isinstance(obstacles, (str, bytes, Mapping)):
        obstacles = []
    rays = render_state.get("rays", {})
    rays_map = rays if isinstance(rays, Mapping) else {}
    return {
        "width": int(width),
        "height": int(height),
        "step_count": int(_finite_float(render_state.get("step_count", 0), 0.0)),
        "backend": str(render_state.get("backend") or ""),
        "wolf": _entity_to_json(render_state.get("wolf", {})),
        "sheep": _entity_to_json(render_state.get("sheep", {})),
        "obstacles": [_obstacle_to_json(obstacle) for obstacle in obstacles],
        "rays": {
            "wolf": _ray_role_to_json(rays_map.get("wolf")),
            "sheep": _ray_role_to_json(rays_map.get("sheep")),
        },
    }


def json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float):
        return value if np.isfinite(value) else 0.0
    return value
