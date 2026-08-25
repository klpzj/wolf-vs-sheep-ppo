from __future__ import annotations

from pathlib import Path
from typing import Mapping

from wvs_ppo.config import TrainConfig


ROLES = ("wolf", "sheep")


def find_latest_checkpoints(
    values: Mapping[str, object],
    project_root: str | Path | None = None,
) -> dict[str, Path]:
    """Find the newest wolf/sheep checkpoint files visible from the GUI config."""
    latest: dict[str, tuple[float, Path]] = {}
    for path in _iter_checkpoint_paths(values, project_root):
        role = role_from_checkpoint_path(path)
        if role not in ROLES:
            continue
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        current = latest.get(role)
        if current is None or mtime > current[0]:
            latest[role] = (mtime, path)
    return {role: path for role, (_mtime, path) in latest.items()}


def resolve_latest_checkpoint_values(
    values: Mapping[str, object],
    project_root: str | Path | None = None,
) -> dict[str, object]:
    resolved = dict(values)
    if not _coerce_bool(resolved.get("use_latest_checkpoints", False)):
        return resolved
    latest = find_latest_checkpoints(resolved, project_root)
    for role, key in (("wolf", "wolf_checkpoint"), ("sheep", "sheep_checkpoint")):
        path = latest.get(role)
        if path is not None:
            resolved[key] = str(path)
    return resolved


def role_from_checkpoint_path(path: str | Path) -> str:
    checkpoint_path = Path(path)
    for part in reversed(checkpoint_path.parts):
        lowered = part.lower()
        if lowered in ROLES:
            return lowered
    name = checkpoint_path.name.lower()
    for role in ROLES:
        if name.startswith(role):
            return role
    return ""


def _iter_checkpoint_paths(
    values: Mapping[str, object],
    project_root: str | Path | None,
) -> list[Path]:
    root = Path(project_root) if project_root is not None else Path.cwd()
    checkpoint_dir_value = str(values.get("checkpoint_dir") or TrainConfig.checkpoint_dir)
    run_root_value = str(values.get("run_root") or TrainConfig.run_root)
    run_id_value = str(values.get("run_id") or TrainConfig.run_id).strip()
    use_run_dir = _coerce_bool(values.get("use_run_dir", TrainConfig.use_run_dir))
    recursive_roots: list[Path] = [
        _resolve_project_path(checkpoint_dir_value, root),
        _resolve_project_path(run_root_value, root),
        root / "checkpoints",
        root / "runs",
    ]
    if use_run_dir and run_id_value:
        checkpoint_dir = Path(checkpoint_dir_value)
        if not checkpoint_dir.is_absolute():
            recursive_roots.append(_resolve_project_path(run_root_value, root) / run_id_value / checkpoint_dir)

    seen_roots: set[Path] = set()
    paths: list[Path] = []
    for candidate in recursive_roots:
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate.absolute()
        if resolved in seen_roots or not candidate.exists():
            continue
        seen_roots.add(resolved)
        if candidate.is_file():
            if candidate.suffix == ".pt":
                paths.append(candidate)
            continue
        paths.extend(path for path in candidate.rglob("*.pt") if path.is_file())

    paths.extend(path for path in root.glob("*.pt") if path.is_file())
    return paths


def _resolve_project_path(value: str | Path, project_root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _coerce_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)
