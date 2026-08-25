from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog, QComboBox, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from wvs_ppo.gui_qt.charts import MetricCards, MetricPlotGrid
from wvs_ppo.gui_qt.metrics_store import MetricsStore


class MetricDashboard(QWidget):
    def __init__(self, csv_path: str | Path | None = None) -> None:
        super().__init__()
        self.store = MetricsStore(csv_path)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)

        root = QVBoxLayout(self)
        controls = QHBoxLayout()
        self.path_label = QLabel(str(csv_path or "尚未设置 train.csv"))
        self.interval_box = QComboBox()
        for label, msec in (("0.5s", 500), ("1s", 1000), ("2s", 2000), ("5s", 5000)):
            self.interval_box.addItem(label, msec)
        self.interval_box.setCurrentIndex(1)
        self.window_box = QComboBox()
        for label, rows in (("最近 100", 100), ("最近 500", 500), ("最近 2000", 2000), ("最近 5000", 5000), ("全部", 0)):
            self.window_box.addItem(label, rows)
        self.window_box.setCurrentIndex(3)
        self.toggle_button = QPushButton("自动刷新")
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(True)
        self.refresh_button = QPushButton("立即刷新")
        self.open_csv_button = QPushButton("打开 CSV")
        self.export_button = QPushButton("导出图表")
        controls.addWidget(self.path_label, stretch=1)
        controls.addWidget(QLabel("间隔"))
        controls.addWidget(self.interval_box)
        controls.addWidget(QLabel("窗口"))
        controls.addWidget(self.window_box)
        controls.addWidget(self.toggle_button)
        controls.addWidget(self.refresh_button)
        controls.addWidget(self.open_csv_button)
        controls.addWidget(self.export_button)
        root.addLayout(controls)

        self.cards = MetricCards()
        root.addWidget(self.cards)
        self.plots = MetricPlotGrid()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.plots)
        root.addWidget(scroll, stretch=1)

        self.interval_box.currentIndexChanged.connect(self._restart_timer)
        self.window_box.currentIndexChanged.connect(self._change_window)
        self.toggle_button.toggled.connect(self._toggle_timer)
        self.refresh_button.clicked.connect(self.refresh)
        self.open_csv_button.clicked.connect(self.open_csv)
        self.export_button.clicked.connect(self.export_chart_image)
        self._restart_timer()

    def set_csv_path(self, csv_path: str | Path) -> None:
        self.store.set_path(csv_path)
        self.path_label.setText(str(csv_path))
        self.cards.update_cards(None)
        self.refresh()

    def refresh(self) -> None:
        changed = self.store.refresh()
        if changed:
            self.cards.update_cards(self.store.latest())
            self.plots.update_plots(self.store)

    def _restart_timer(self) -> None:
        if self.toggle_button.isChecked():
            self.timer.start(int(self.interval_box.currentData()))

    def _toggle_timer(self, enabled: bool) -> None:
        if enabled:
            self._restart_timer()
        else:
            self.timer.stop()

    def _change_window(self) -> None:
        rows = int(self.window_box.currentData())
        self.store.set_window(None if rows == 0 else rows)
        # Re-read from disk so increasing the window can recover rows that were dropped.
        self.store.reset()
        self.refresh()

    def open_csv(self) -> None:
        if self.store.path and self.store.path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.store.path)))

    def export_chart_image(self) -> None:
        selected, _filter = QFileDialog.getSaveFileName(
            self,
            "导出图表",
            "metrics_dashboard.png",
            "PNG image (*.png);;All files (*)",
        )
        if selected:
            self.grab().save(selected)
