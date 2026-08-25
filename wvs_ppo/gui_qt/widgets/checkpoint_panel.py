from __future__ import annotations

from pathlib import Path
from typing import Mapping

from PySide6.QtWidgets import QHBoxLayout, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from wvs_ppo.gui_qt.checkpoint_inspector import CheckpointReport, inspect_checkpoint
from wvs_ppo.gui_qt.checkpoint_selection import resolve_latest_checkpoint_values
from wvs_ppo.gui_qt.config_model import config_from_values


class CheckpointInspectorPanel(QWidget):
    COLUMNS = ("用途", "路径", "状态", "role", "obs_shape", "action_dim", "提示")

    def __init__(self, values: Mapping[str, object] | None = None, base_path: str | Path | None = None) -> None:
        super().__init__()
        self.values = dict(values or {})
        self.base_path = Path(base_path) if base_path else Path.cwd()
        self.last_reports: list[tuple[str, CheckpointReport]] = []

        root = QVBoxLayout(self)
        controls = QHBoxLayout()
        self.refresh_button = QPushButton("重新检查")
        controls.addWidget(self.refresh_button)
        controls.addStretch(1)
        root.addLayout(controls)

        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        root.addWidget(self.table)
        self.refresh_button.clicked.connect(self.refresh)

    def set_values(self, values: Mapping[str, object]) -> None:
        self.values = dict(values)

    def refresh(self) -> list[tuple[str, CheckpointReport]]:
        self.last_reports = inspect_values(self.values, base_path=self.base_path)
        self.table.setRowCount(len(self.last_reports))
        for row, (label, report) in enumerate(self.last_reports):
            status = "通过" if report.compatible else "错误"
            if report.compatible and report.warnings:
                status = "警告"
            messages = "; ".join(report.errors + report.warnings)
            values = [
                label,
                str(report.path),
                status,
                report.role,
                str(report.obs_shape or ""),
                str(report.action_dim or ""),
                messages,
            ]
            for col, value in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(value))
        self.table.resizeColumnsToContents()
        return self.last_reports


def inspect_values(values: Mapping[str, object], base_path: str | Path | None = None) -> list[tuple[str, CheckpointReport]]:
    gui_config = config_from_values(resolve_latest_checkpoint_values(values, base_path))
    from wvs_ppo.runners.train import training_config_hash

    config_hash = training_config_hash(
        gui_config.env_cfg,
        gui_config.obs_cfg,
        gui_config.reward_cfg,
        gui_config.model_cfg,
        gui_config.ppo_cfg,
    )
    expected_shape = (gui_config.obs_cfg.token_count, gui_config.obs_cfg.token_feature_dim)
    candidates = (
        ("初始化狼", gui_config.wolf_checkpoint, "wolf"),
        ("初始化羊", gui_config.sheep_checkpoint, "sheep"),
        ("狼固定对手", gui_config.train_cfg.wolf_opponent_checkpoint, "wolf"),
        ("羊固定对手", gui_config.train_cfg.sheep_opponent_checkpoint, "sheep"),
    )
    base = Path(base_path) if base_path else Path.cwd()
    reports: list[tuple[str, CheckpointReport]] = []
    for label, path, role in candidates:
        if not path:
            continue
        checkpoint_path = Path(path)
        if not checkpoint_path.is_absolute():
            checkpoint_path = base / checkpoint_path
        reports.append(
            (
                label,
                inspect_checkpoint(
                    checkpoint_path,
                    expected_role=role,
                    expected_obs_shape=expected_shape,
                    expected_config_hash=config_hash,
                ),
            )
        )
    return reports
