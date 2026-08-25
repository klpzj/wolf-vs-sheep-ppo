from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wvs_ppo.run_ids import RUN_ID_AUTO, is_generated_run_id


@dataclass
class RunSummary:
    run_id: str
    path: Path
    started_at: float
    updated_at: float
    train_csv: Path | None
    gui_config: Path | None
    resolved_config: Path | None
    config_path: Path | None
    latest_checkpoint: Path | None
    latest_checkpoints: dict[str, Path]
    final_metrics: dict[str, Any]
    has_skipped_minibatches: bool


class RunStore:
    def __init__(self, run_root: str | Path = "runs") -> None:
        self.run_root = Path(run_root)

    def scan(self) -> list[RunSummary]:
        if not self.run_root.exists():
            return []
        summaries = [self._summarize(path) for path in self.run_root.iterdir() if path.is_dir()]
        return sorted(summaries, key=lambda item: item.updated_at, reverse=True)

    def _summarize(self, run_path: Path) -> RunSummary:
        train_csv = run_path / "logs" / "train.csv"
        if not train_csv.exists():
            train_csv = None
        gui_config = run_path / "gui_config.json"
        if not gui_config.exists():
            gui_config = None
        resolved_config = run_path / "resolved_config.json"
        if not resolved_config.exists():
            resolved_config = None
        config_path = gui_config or resolved_config
        final_metrics = _last_csv_row(train_csv) if train_csv else {}
        checkpoints = sorted((run_path / "checkpoints").rglob("*.pt")) if (run_path / "checkpoints").exists() else []
        latest_checkpoint = max(checkpoints, key=lambda path: path.stat().st_mtime) if checkpoints else None
        latest_checkpoints = _latest_checkpoints_by_role(checkpoints)
        mtimes = [run_path.stat().st_mtime]
        for candidate in (train_csv, gui_config, resolved_config, latest_checkpoint):
            if candidate and candidate.exists():
                mtimes.append(candidate.stat().st_mtime)
        has_skipped = _positive(final_metrics.get("wolf_skipped_minibatches")) or _positive(final_metrics.get("sheep_skipped_minibatches"))
        return RunSummary(
            run_id=run_path.name,
            path=run_path,
            started_at=run_path.stat().st_ctime,
            updated_at=max(mtimes),
            train_csv=train_csv,
            gui_config=gui_config,
            resolved_config=resolved_config,
            config_path=config_path,
            latest_checkpoint=latest_checkpoint,
            latest_checkpoints=latest_checkpoints,
            final_metrics=final_metrics,
            has_skipped_minibatches=has_skipped,
        )

    def load_config(self, run_id: str) -> dict[str, Any]:
        run_path = self.run_root / run_id
        path = run_path / "gui_config.json"
        resolved = False
        if not path.exists():
            path = run_path / "resolved_config.json"
            resolved = True
        if not path.exists():
            raise FileNotFoundError(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if resolved:
            data = _normalize_resolved_config_for_new_run(data, run_path)
        else:
            data = _normalize_gui_config_for_new_run(data)
        return data


def _last_csv_row(path: Path) -> dict[str, Any]:
    last: dict[str, Any] = {}
    try:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                last = {key: _coerce(value) for key, value in row.items()}
    except OSError:
        return {}
    return last


def _coerce(value: str | None) -> Any:
    if value is None or value == "":
        return ""
    try:
        number = float(value)
    except ValueError:
        return value
    if number.is_integer():
        return int(number)
    return number


def _positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and value > 0


def _latest_checkpoints_by_role(paths: list[Path]) -> dict[str, Path]:
    latest: dict[str, Path] = {}
    for path in paths:
        role = _role_from_checkpoint_path(path)
        if role not in {"wolf", "sheep"}:
            continue
        current = latest.get(role)
        if current is None or path.stat().st_mtime > current.stat().st_mtime:
            latest[role] = path
    return latest


def _role_from_checkpoint_path(path: Path) -> str:
    for part in reversed(path.parts):
        lowered = part.lower()
        if lowered in {"wolf", "sheep"}:
            return lowered
    name = path.name.lower()
    if name.startswith("wolf"):
        return "wolf"
    if name.startswith("sheep"):
        return "sheep"
    return ""


def _normalize_resolved_config_for_new_run(data: dict[str, Any], run_path: Path) -> dict[str, Any]:
    train_cfg = dict(data.get("TrainConfig", {})) if isinstance(data.get("TrainConfig"), dict) else {}
    run_id = str(train_cfg.get("run_id") or run_path.name)
    for key in ("checkpoint_dir", "log_dir"):
        if key in train_cfg:
            train_cfg[key] = _strip_run_prefix(str(train_cfg[key]), run_path, run_id)
    train_cfg["run_id"] = "auto"
    train_cfg["resume"] = False
    data["TrainConfig"] = train_cfg
    return data


def _normalize_gui_config_for_new_run(data: dict[str, Any]) -> dict[str, Any]:
    train_cfg = dict(data.get("TrainConfig", {})) if isinstance(data.get("TrainConfig"), dict) else {}
    if is_generated_run_id(train_cfg.get("run_id")):
        train_cfg["run_id"] = RUN_ID_AUTO
        data["TrainConfig"] = train_cfg
    return data


def _strip_run_prefix(path_value: str, run_path: Path, run_id: str) -> str:
    path = Path(path_value)
    if path.is_absolute():
        try:
            return str(path.resolve().relative_to(run_path.resolve()))
        except ValueError:
            return path_value
    parts = path.parts
    if run_id in parts:
        index = len(parts) - 1 - list(reversed(parts)).index(run_id)
        remaining = parts[index + 1 :]
        if remaining:
            return str(Path(*remaining))
    return path.name if path.name in {"logs", "checkpoints"} else path_value
