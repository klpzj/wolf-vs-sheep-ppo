from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wvs_ppo.types import ACTION_DIM


DEFAULT_OBS_SHAPE = (35, 8)


@dataclass
class CheckpointReport:
    path: Path
    exists: bool
    loadable: bool = False
    action_dim: int | None = None
    obs_shape: tuple[int, ...] | None = None
    role: str = ""
    config_hash: str = ""
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def compatible(self) -> bool:
        return self.exists and self.loadable and not self.errors


def inspect_checkpoint(
    path: str | Path,
    expected_role: str | None = None,
    expected_action_dim: int = ACTION_DIM,
    expected_obs_shape: tuple[int, int] = DEFAULT_OBS_SHAPE,
    expected_config_hash: str | None = None,
) -> CheckpointReport:
    checkpoint_path = Path(path)
    report = CheckpointReport(path=checkpoint_path, exists=checkpoint_path.exists())
    if not report.exists:
        report.errors.append("checkpoint file does not exist")
        return report

    payload: dict[str, Any] | None = None
    sidecar = checkpoint_path.with_suffix(".json")
    if sidecar.exists():
        try:
            report.metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            report.warnings.append(f"failed to read sidecar metadata: {exc}")

    try:
        import torch

        payload = torch.load(checkpoint_path, map_location="cpu")
        report.loadable = True
    except Exception as exc:  # noqa: BLE001 - this is an inspector, not a loader.
        report.errors.append(f"torch.load failed: {exc}")
        return report

    if isinstance(payload, dict):
        report.action_dim = _maybe_int(payload.get("action_dim"))
        report.obs_shape = _shape_tuple(payload.get("obs_shape"))
        metadata = payload.get("metadata")
        if isinstance(metadata, dict):
            report.metadata.update(metadata)

    report.role = str(report.metadata.get("role") or "")
    report.config_hash = str(report.metadata.get("config_hash") or "")

    if report.action_dim != expected_action_dim:
        report.errors.append(f"action_dim mismatch: expected {expected_action_dim}, got {report.action_dim}")
    if report.obs_shape != tuple(expected_obs_shape):
        report.errors.append(f"obs_shape mismatch: expected {tuple(expected_obs_shape)}, got {report.obs_shape}")
    if expected_role and report.role and report.role != expected_role:
        report.errors.append(f"role mismatch: expected {expected_role}, got {report.role}")
    if expected_config_hash and report.config_hash and report.config_hash != expected_config_hash:
        report.warnings.append("config_hash differs from current config")
    return report


def _maybe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _shape_tuple(value: Any) -> tuple[int, ...] | None:
    if value is None:
        return None
    try:
        return tuple(int(item) for item in value)
    except (TypeError, ValueError):
        return None
