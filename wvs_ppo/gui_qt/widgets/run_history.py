from __future__ import annotations

import datetime as dt
from pathlib import Path

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from wvs_ppo.gui_qt.run_store import RunStore, RunSummary


class RunHistoryWidget(QWidget):
    load_metrics_requested = Signal(object)
    load_config_requested = Signal(dict)
    resume_config_requested = Signal(dict)

    COLUMNS = (
        "run_id",
        "last_update",
        "checkpoint",
        "caught",
        "timeout",
        "wolf_return",
        "sheep_return",
        "skipped_mb",
    )

    def __init__(self, run_root: str | Path = "runs") -> None:
        super().__init__()
        self.store = RunStore(run_root)
        self.summaries: list[RunSummary] = []

        root = QVBoxLayout(self)
        buttons = QHBoxLayout()
        self.refresh_button = QPushButton("刷新")
        self.open_button = QPushButton("打开目录")
        self.metrics_button = QPushButton("加载指标")
        self.config_button = QPushButton("加载配置")
        self.resume_button = QPushButton("从最新 checkpoint 续训")
        for button in (self.refresh_button, self.open_button, self.metrics_button, self.config_button, self.resume_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        root.addLayout(buttons)

        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        root.addWidget(self.table)

        self.refresh_button.clicked.connect(self.refresh)
        self.open_button.clicked.connect(self.open_selected)
        self.metrics_button.clicked.connect(self.load_selected_metrics)
        self.config_button.clicked.connect(self.load_selected_config)
        self.resume_button.clicked.connect(self.resume_selected)
        self.refresh()

    def set_run_root(self, run_root: str | Path) -> None:
        self.store = RunStore(run_root)
        self.refresh()

    def refresh(self) -> None:
        self.summaries = self.store.scan()
        self.table.setRowCount(len(self.summaries))
        for row, summary in enumerate(self.summaries):
            values = [
                summary.run_id,
                _format_time(summary.updated_at),
                str(summary.latest_checkpoint.name if summary.latest_checkpoint else ""),
                _metric(summary, "caught_rate_100"),
                _metric(summary, "timeout_rate_100"),
                _metric(summary, "wolf_return_mean_100"),
                _metric(summary, "sheep_return_mean_100"),
                "yes" if summary.has_skipped_minibatches else "",
            ]
            for col, value in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(value))
        self.table.resizeColumnsToContents()

    def selected_summary(self) -> RunSummary | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        index = rows[0].row()
        if index < 0 or index >= len(self.summaries):
            return None
        return self.summaries[index]

    def open_selected(self) -> None:
        summary = self.selected_summary()
        if summary:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(summary.path)))

    def load_selected_metrics(self) -> None:
        summary = self.selected_summary()
        if summary and summary.train_csv:
            self.load_metrics_requested.emit(summary.train_csv)

    def load_selected_config(self) -> None:
        summary = self.selected_summary()
        if summary and summary.config_path:
            self.load_config_requested.emit(self.store.load_config(summary.run_id))

    def resume_selected(self) -> None:
        summary = self.selected_summary()
        if not summary or not summary.config_path:
            return
        data = self.store.load_config(summary.run_id)
        checkpoints = dict(data.get("Checkpoints", {})) if isinstance(data.get("Checkpoints"), dict) else {}
        if "wolf" in summary.latest_checkpoints:
            checkpoints["wolf"] = str(summary.latest_checkpoints["wolf"])
        if "sheep" in summary.latest_checkpoints:
            checkpoints["sheep"] = str(summary.latest_checkpoints["sheep"])
        data["Checkpoints"] = checkpoints
        train_cfg = dict(data.get("TrainConfig", {})) if isinstance(data.get("TrainConfig"), dict) else {}
        train_cfg["run_id"] = "auto"
        train_cfg["resume"] = False
        data["TrainConfig"] = train_cfg
        self.resume_config_requested.emit(data)


def _format_time(timestamp: float) -> str:
    return dt.datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")


def _metric(summary: RunSummary, key: str) -> str:
    value = summary.final_metrics.get(key, "")
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)
