from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

try:
    import pyqtgraph as pg
except ModuleNotFoundError:  # pragma: no cover - exercised on machines without GUI extras.
    pg = None  # type: ignore[assignment]

from PySide6.QtWidgets import QGridLayout, QLabel, QTableWidget, QTableWidgetItem, QWidget

from wvs_ppo.gui_qt.metrics_store import MetricRow, MetricsStore


@dataclass(frozen=True)
class MetricGroup:
    title: str
    keys: tuple[str, ...]


METRIC_GROUPS: tuple[MetricGroup, ...] = (
    MetricGroup(
        "性能",
        (
            "steps_per_sec",
            "rollout_steps_per_sec",
            "update_seconds",
            "rollout_seconds",
            "env_step_seconds",
            "policy_seconds",
            "opponent_policy_seconds",
            "ppo_update_seconds",
        ),
    ),
    MetricGroup("胜负", ("caught_rate_100", "timeout_rate_100")),
    MetricGroup("碰撞", ("wolf_crash_rate_100", "sheep_crash_rate_100", "wolf_crash_speed_mean_100", "sheep_crash_speed_mean_100")),
    MetricGroup("回报", ("wolf_return_mean_100", "sheep_return_mean_100")),
    MetricGroup("PPO Loss", ("wolf_policy_loss", "sheep_policy_loss", "wolf_value_loss", "sheep_value_loss")),
    MetricGroup("探索", ("wolf_entropy", "sheep_entropy")),
    MetricGroup("稳定性", ("wolf_approx_kl", "sheep_approx_kl", "wolf_clip_fraction", "sheep_clip_fraction", "wolf_grad_norm", "sheep_grad_norm")),
    MetricGroup("异常", ("wolf_skipped_minibatches", "sheep_skipped_minibatches")),
    MetricGroup("对手来源", ("current_action_ratio", "pool_action_ratio", "rule_action_ratio", "random_action_ratio", "checkpoint_action_ratio")),
)


CARD_KEYS: tuple[str, ...] = (
    "steps_per_sec",
    "rollout_steps_per_sec",
    "update_seconds",
    "rollout_seconds",
    "env_step_seconds",
    "ppo_update_seconds",
    "caught_rate_100",
    "timeout_rate_100",
    "wolf_return_mean_100",
    "sheep_return_mean_100",
    "wolf_approx_kl",
    "sheep_approx_kl",
    "wolf_grad_norm",
    "sheep_grad_norm",
    "wolf_skipped_minibatches",
    "sheep_skipped_minibatches",
)


class MetricCards(QWidget):
    def __init__(self, keys: Iterable[str] = CARD_KEYS) -> None:
        super().__init__()
        self.labels: dict[str, QLabel] = {}
        layout = QGridLayout(self)
        for index, key in enumerate(keys):
            title = QLabel(key)
            value = QLabel("-")
            value.setStyleSheet("font-weight: 700; font-size: 16px;")
            layout.addWidget(title, index // 4 * 2, index % 4)
            layout.addWidget(value, index // 4 * 2 + 1, index % 4)
            self.labels[key] = value

    def update_cards(self, row: MetricRow | None) -> None:
        for key, label in self.labels.items():
            value = row.get(key) if row else None
            if isinstance(value, float):
                label.setText(f"{value:.4g}")
            elif value is None:
                label.setText("-")
            else:
                label.setText(str(value))


class MetricPlotGrid(QWidget):
    def __init__(self, groups: Iterable[MetricGroup] = METRIC_GROUPS) -> None:
        super().__init__()
        self.groups = tuple(groups)
        self.plots: dict[str, object] = {}
        self.curves: dict[str, object] = {}
        self.table: QTableWidget | None = None
        layout = QGridLayout(self)
        if pg is None:
            self.table = QTableWidget(0, 5)
            self.table.setHorizontalHeaderLabels(("group", "metric", "latest", "min", "max"))
            layout.addWidget(self.table, 0, 0)
            return

        pg.setConfigOptions(antialias=True)
        palette = ["#d54e21", "#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#17becf", "#bcbd22"]
        for group_index, group in enumerate(self.groups):
            plot = pg.PlotWidget(title=group.title)
            plot.showGrid(x=True, y=True, alpha=0.25)
            plot.addLegend(offset=(10, 10))
            for key_index, key in enumerate(group.keys):
                color = palette[key_index % len(palette)]
                curve = plot.plot([], [], pen=pg.mkPen(color=color, width=2), name=key)
                self.curves[key] = curve
            self.plots[group.title] = plot
            layout.addWidget(plot, group_index // 2, group_index % 2)

    def update_plots(self, store: MetricsStore, x_key: str = "update") -> None:
        if self.table is not None:
            self._update_table(store)
            return
        for key, curve in self.curves.items():
            xs, ys = store.series(key, x_key=x_key)
            curve.setData(xs, ys)

    def _update_table(self, store: MetricsStore) -> None:
        rows: list[tuple[str, str, str, str, str]] = []
        for group in self.groups:
            for key in group.keys:
                _xs, ys = store.series(key)
                if not ys:
                    rows.append((group.title, key, "-", "-", "-"))
                    continue
                rows.append((group.title, key, f"{ys[-1]:.4g}", f"{min(ys):.4g}", f"{max(ys):.4g}"))
        assert self.table is not None
        self.table.setRowCount(len(rows))
        for row_idx, values in enumerate(rows):
            for col_idx, value in enumerate(values):
                self.table.setItem(row_idx, col_idx, QTableWidgetItem(value))
        self.table.resizeColumnsToContents()
