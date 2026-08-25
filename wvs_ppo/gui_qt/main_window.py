from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from wvs_ppo.gui_qt.command_builder import build_train_command, command_to_string, write_command_file
from wvs_ppo.gui_qt.checkpoint_selection import find_latest_checkpoints
from wvs_ppo.gui_qt.config_model import (
    config_from_json_dict,
    config_from_values,
    default_values,
    load_gui_config,
    load_persistent_defaults,
    save_gui_config,
    save_persistent_defaults,
    validate_values,
    values_from_config,
)
from wvs_ppo.gui_qt.param_schema import GROUP_LABELS, PARAMS_BY_KEY, ParamSpec, specs_for_group
from wvs_ppo.gui_qt.presets import REWARD_PRESETS, TRAINING_PRESETS, apply_preset, load_user_preset, save_user_preset
from wvs_ppo.gui_qt.process_manager import TrainingProcessManager
from wvs_ppo.gui_qt.widgets.checkpoint_panel import CheckpointInspectorPanel, inspect_values
from wvs_ppo.gui_qt.widgets.log_viewer import LogViewerWidget
from wvs_ppo.gui_qt.widgets.metric_dashboard import MetricDashboard
from wvs_ppo.gui_qt.widgets.run_history import RunHistoryWidget
from wvs_ppo.run_ids import RUN_ID_AUTO, make_run_id, should_refresh_run_id


class TrainingMainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.project_root = Path(__file__).resolve().parents[2]
        self.values = load_persistent_defaults(self.project_root)
        if should_refresh_run_id(self.values.get("run_id")):
            self.values["run_id"] = make_run_id()
        self.widgets: dict[str, QWidget] = {}
        self.process_manager = TrainingProcessManager(self.project_root, self)
        self.process_manager.output.connect(self._append_stdout)
        self.process_manager.error_output.connect(self._append_stdout)
        self.process_manager.finished.connect(self._process_finished)
        self.process_manager.failed.connect(self._process_failed)

        self.setWindowTitle("Wolf vs Sheep PPO Qt Training Console")
        self.resize(1320, 860)
        self._build_ui()
        self._refresh_command()

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        self.status_label = QLabel("空闲")
        root.addWidget(self.status_label)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.nav = QListWidget()
        self.nav.setMaximumWidth(210)
        self.stack = QStackedWidget()
        splitter.addWidget(self.nav)
        splitter.addWidget(self.stack)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, stretch=4)

        for group, label in GROUP_LABELS.items():
            specs = specs_for_group(group)
            if not specs:
                continue
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, group)
            self.nav.addItem(item)
            self.stack.addWidget(self._build_group_page(group, specs))
        self.metric_dashboard = MetricDashboard(self._current_train_csv_path())
        self._add_custom_page("实时监控", self.metric_dashboard)
        self.checkpoint_panel = CheckpointInspectorPanel(self.values, base_path=self.project_root)
        self._add_custom_page("Checkpoint 检查", self.checkpoint_panel)
        self.run_history = RunHistoryWidget(self.project_root / str(self.values.get("run_root", "runs")))
        self.run_history.load_metrics_requested.connect(self.metric_dashboard.set_csv_path)
        self.run_history.load_config_requested.connect(self._load_config_from_history)
        self.run_history.resume_config_requested.connect(self._load_config_from_history)
        self._add_custom_page("运行历史", self.run_history)
        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav.setCurrentRow(0)

        self.command_text = QPlainTextEdit()
        self.command_text.setReadOnly(True)
        self.command_text.setMaximumBlockCount(4)
        root.addWidget(QLabel("命令预览"))
        root.addWidget(self.command_text, stretch=1)

        buttons = QHBoxLayout()
        self.preset_box = QComboBox()
        self.preset_box.addItems(TRAINING_PRESETS.keys())
        self.apply_preset_button = QPushButton("应用预设")
        self.validate_button = QPushButton("验证配置")
        self.checkpoint_button = QPushButton("检查 checkpoint")
        self.save_config_button = QPushButton("保存配置")
        self.load_config_button = QPushButton("加载配置")
        self.copy_button = QPushButton("复制命令")
        self.start_button = QPushButton("开始训练")
        self.stop_button = QPushButton("优雅停止")
        self.force_button = QPushButton("强制停止")
        self.stop_button.setEnabled(False)
        self.force_button.setEnabled(False)
        self.apply_preset_button.clicked.connect(self._apply_preset)
        self.validate_button.clicked.connect(lambda: self._validate_config())
        self.checkpoint_button.clicked.connect(lambda: self._validate_checkpoints(show_success=True))
        self.save_config_button.clicked.connect(self._save_config_as)
        self.load_config_button.clicked.connect(self._load_config_file)
        self.copy_button.clicked.connect(self._copy_command)
        self.start_button.clicked.connect(self._start_training)
        self.stop_button.clicked.connect(self._request_stop)
        self.force_button.clicked.connect(self._force_stop)
        buttons.addWidget(self.preset_box)
        buttons.addWidget(self.apply_preset_button)
        for button in (
            self.validate_button,
            self.checkpoint_button,
            self.save_config_button,
            self.load_config_button,
            self.copy_button,
            self.start_button,
            self.stop_button,
            self.force_button,
        ):
            buttons.addWidget(button)
        buttons.addStretch(1)
        root.addLayout(buttons)

        self.log_viewer = LogViewerWidget()
        root.addWidget(QLabel("实时日志"))
        root.addWidget(self.log_viewer, stretch=2)
        self.setCentralWidget(central)

    def _add_custom_page(self, label: str, widget: QWidget) -> None:
        item = QListWidgetItem(label)
        item.setData(Qt.ItemDataRole.UserRole, label)
        self.nav.addItem(item)
        self.stack.addWidget(widget)

    def _build_group_page(self, group: str, specs: tuple[ParamSpec, ...]) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        for spec in specs:
            editor = self._create_editor(spec)
            self.widgets[spec.key] = editor
            label = QLabel(spec.label_zh)
            tooltip = spec.help_zh if not spec.risk_zh else f"{spec.help_zh}\n风险：{spec.risk_zh}"
            label.setToolTip(tooltip)
            editor.setToolTip(tooltip)
            form.addRow(label, editor)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        container = QWidget()
        layout = QVBoxLayout(container)
        if group == "reward":
            reward_controls = QHBoxLayout()
            self.reward_preset_box = QComboBox()
            self.reward_preset_box.addItems(REWARD_PRESETS.keys())
            apply_reward_button = QPushButton("应用奖励预设")
            save_reward_button = QPushButton("保存奖励预设")
            load_reward_button = QPushButton("加载奖励预设")
            apply_reward_button.clicked.connect(self._apply_reward_preset)
            save_reward_button.clicked.connect(self._save_reward_preset)
            load_reward_button.clicked.connect(self._load_reward_preset)
            reward_controls.addWidget(QLabel("奖励预设"))
            reward_controls.addWidget(self.reward_preset_box)
            reward_controls.addWidget(apply_reward_button)
            reward_controls.addWidget(save_reward_button)
            reward_controls.addWidget(load_reward_button)
            reward_controls.addStretch(1)
            layout.addLayout(reward_controls)
        layout.addWidget(scroll)
        return container

    def _create_editor(self, spec: ParamSpec) -> QWidget:
        value = self.values.get(spec.key, spec.default)
        if spec.value_type is bool:
            editor = QCheckBox()
            editor.setChecked(bool(value))
            editor.toggled.connect(lambda checked, key=spec.key: self._set_value(key, checked))
            return editor
        if spec.choices:
            editor = QComboBox()
            for choice in spec.choices:
                editor.addItem(str(choice), choice)
            index = editor.findText(str(value))
            if index >= 0:
                editor.setCurrentIndex(index)
            editor.currentIndexChanged.connect(lambda _idx, key=spec.key, widget=editor: self._set_value(key, widget.currentData()))
            return editor

        editor = QPlainTextEdit(str(value))
        editor.setMaximumHeight(44)
        editor.setReadOnly(spec.read_only)
        editor.textChanged.connect(lambda key=spec.key, widget=editor: self._set_value(key, widget.toPlainText().strip()))
        return editor

    def _persist_values(self) -> None:
        save_persistent_defaults(self.values, self.project_root)

    def closeEvent(self, event: Any) -> None:
        self._persist_values()
        super().closeEvent(event)

    def _set_value(self, key: str, value: Any) -> None:
        spec = PARAMS_BY_KEY[key]
        if spec.value_type is bool:
            self.values[key] = bool(value)
        else:
            self.values[key] = value
        if key == "use_latest_checkpoints" and bool(self.values[key]):
            self._select_latest_checkpoints(show_warning=True)
            return
        self._refresh_command()
        self._persist_values()
        if key in {"run_root", "run_id", "log_dir", "use_run_dir"} and hasattr(self, "metric_dashboard"):
            self.metric_dashboard.set_csv_path(self._current_train_csv_path())
        if key == "run_root" and hasattr(self, "run_history"):
            self.run_history.set_run_root(self._resolve_project_path(str(value)))

    def _command(self) -> list[str]:
        return build_train_command(self.values, project_root=self.project_root)

    def _refresh_command(self) -> None:
        try:
            text = command_to_string(self._command())
        except Exception as exc:
            text = f"配置尚未可用：{exc}"
        self.command_text.setPlainText(text)
        if hasattr(self, "checkpoint_panel"):
            self.checkpoint_panel.set_values(self.values)

    def _validate_config(self, show_success: bool = True) -> bool:
        errors, warnings = validate_values(self.values, base_path=self.project_root)
        if errors:
            QMessageBox.critical(self, "配置错误", "\n".join(errors))
            return False
        if warnings:
            QMessageBox.warning(self, "配置提示", "\n".join(warnings))
        elif show_success:
            QMessageBox.information(self, "配置有效", "当前配置通过基础校验。")
        return True

    def _copy_command(self) -> None:
        QGuiApplication.clipboard().setText(self.command_text.toPlainText())
        self.status_label.setText("命令已复制")

    def _apply_preset(self) -> None:
        preset_name = self.preset_box.currentText()
        self.values = apply_preset(self.values, TRAINING_PRESETS[preset_name])
        self._sync_widgets_from_values()
        self._refresh_command()
        self._persist_values()
        self.status_label.setText(f"已应用预设：{preset_name}")

    def _apply_reward_preset(self) -> None:
        preset_name = self.reward_preset_box.currentText()
        self.values = apply_preset(self.values, REWARD_PRESETS[preset_name])
        self._sync_widgets_from_values()
        self._refresh_command()
        self._persist_values()
        self.status_label.setText(f"已应用奖励预设：{preset_name}")

    def _save_config_as(self) -> None:
        default_path = self._current_run_output_dir() / "gui_config.json"
        selected, _filter = QFileDialog.getSaveFileName(self, "保存配置", str(default_path), "JSON (*.json);;All files (*)")
        if not selected:
            return
        save_gui_config(selected, config_from_values(self.values))
        self.status_label.setText(f"已保存配置：{selected}")

    def _load_config_file(self) -> None:
        selected, _filter = QFileDialog.getOpenFileName(self, "加载配置", str(self.project_root), "JSON (*.json);;All files (*)")
        if not selected:
            return
        gui_config = load_gui_config(selected)
        self._apply_gui_config(gui_config)
        self._persist_values()
        self.status_label.setText(f"已加载配置：{selected}")

    def _save_reward_preset(self) -> None:
        selected, _filter = QFileDialog.getSaveFileName(
            self,
            "保存奖励预设",
            str(self.project_root / "reward_preset.json"),
            "JSON (*.json);;All files (*)",
        )
        if not selected:
            return
        reward_values = {spec.key: self.values.get(spec.key, spec.default) for spec in specs_for_group("reward")}
        save_user_preset(selected, reward_values)
        self.status_label.setText(f"已保存奖励预设：{selected}")

    def _load_reward_preset(self) -> None:
        selected, _filter = QFileDialog.getOpenFileName(self, "加载奖励预设", str(self.project_root), "JSON (*.json);;All files (*)")
        if not selected:
            return
        self.values = apply_preset(self.values, load_user_preset(selected))
        self._sync_widgets_from_values()
        self._refresh_command()
        self._persist_values()
        self.status_label.setText(f"已加载奖励预设：{selected}")

    def _select_latest_checkpoints(self, show_warning: bool = False) -> bool:
        latest = find_latest_checkpoints(self.values, self.project_root)
        if not latest:
            if show_warning:
                QMessageBox.warning(self, "未找到 checkpoint", "没有在当前 checkpoint_dir/run_root 中找到 wolf 或 sheep checkpoint。")
            return False
        changed: list[str] = []
        for role, key in (("wolf", "wolf_checkpoint"), ("sheep", "sheep_checkpoint")):
            path = latest.get(role)
            if path is None:
                continue
            self.values[key] = str(path)
            changed.append(f"{role}: {path.name}")
        self._sync_widgets_from_values()
        self._refresh_command()
        self._persist_values()
        if changed:
            self.status_label.setText("已选择最新 checkpoint：" + "，".join(changed))
        return bool(changed)

    def _start_training(self) -> None:
        if self.process_manager.is_running():
            QMessageBox.warning(self, "训练中", "当前已有训练进程在运行。")
            return
        self._ensure_run_id()
        if bool(self.values.get("use_latest_checkpoints")):
            if not self._select_latest_checkpoints(show_warning=True):
                return
        if not self.values.get("stop_file"):
            self.values["stop_file"] = str(Path(".runtime") / "stop_train.flag")
            widget = self.widgets.get("stop_file")
            if isinstance(widget, QPlainTextEdit):
                widget.setPlainText(str(self.values["stop_file"]))
        if not self._validate_config(show_success=False):
            return
        if not self._validate_checkpoints(show_success=False):
            return

        stop_file = self.project_root / str(self.values["stop_file"])
        if stop_file.exists():
            stop_file.unlink()

        command = self._command()
        self._write_run_snapshots(command)
        self.metric_dashboard.set_csv_path(self._current_train_csv_path())
        self.log_viewer.clear()
        self.log_viewer.append_line(command_to_string(command))
        self.log_viewer.append_line("")
        if not self.process_manager.start(command, stop_file=self.values["stop_file"]):
            return
        self.status_label.setText("训练运行中")
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.force_button.setEnabled(True)

    def _append_stdout(self, text: str) -> None:
        self.log_viewer.append_output(text.rstrip())
        if text.startswith("update="):
            self.status_label.setText(text.strip())

    def _request_stop(self) -> None:
        self.process_manager.request_stop()
        self.status_label.setText("已请求优雅停止")
        self.stop_button.setEnabled(False)

    def _force_stop(self) -> None:
        self.process_manager.force_stop()
        self.status_label.setText("已发送强制停止")

    def _process_finished(self, exit_code: int) -> None:
        self.log_viewer.append_line(f"[process exited with code {exit_code}]")
        self.status_label.setText("训练已停止" if exit_code == 0 else f"训练异常退出：{exit_code}")
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.force_button.setEnabled(False)
        self.metric_dashboard.refresh()
        self.run_history.refresh()

    def _process_failed(self, message: str) -> None:
        QMessageBox.critical(self, "启动失败", message)
        self.status_label.setText(f"启动失败：{message}")
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.force_button.setEnabled(False)

    def _sync_widgets_from_values(self) -> None:
        for key, widget in self.widgets.items():
            value = self.values.get(key, PARAMS_BY_KEY[key].default)
            if isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QComboBox):
                index = widget.findText(str(value))
                if index >= 0:
                    widget.setCurrentIndex(index)
            elif isinstance(widget, QPlainTextEdit):
                widget.setPlainText(str(value))
        if hasattr(self, "metric_dashboard"):
            self.metric_dashboard.set_csv_path(self._current_train_csv_path())
        if hasattr(self, "run_history"):
            self.run_history.set_run_root(self._resolve_project_path(str(self.values.get("run_root", "runs"))))

    def _load_config_from_history(self, data: dict[str, object]) -> None:
        gui_config = config_from_json_dict(data)
        self._apply_gui_config(gui_config)
        self._persist_values()
        self.status_label.setText("已从历史 run 加载配置")

    def _apply_gui_config(self, gui_config: object) -> None:
        self.values = values_from_config(gui_config)  # type: ignore[arg-type]
        if should_refresh_run_id(self.values.get("run_id")):
            self.values["run_id"] = RUN_ID_AUTO
        self._sync_widgets_from_values()
        self._refresh_command()

    def _ensure_run_id(self) -> None:
        run_id = str(self.values.get("run_id") or "").strip()
        if should_refresh_run_id(run_id):
            self.values["run_id"] = make_run_id()
            widget = self.widgets.get("run_id")
            if isinstance(widget, QPlainTextEdit):
                widget.setPlainText(str(self.values["run_id"]))

    def _current_train_csv_path(self) -> Path:
        gui_config = config_from_values(self.values)
        log_dir = Path(gui_config.train_cfg.log_dir)
        if log_dir.is_absolute():
            return log_dir / "train.csv"
        if gui_config.train_cfg.use_run_dir and gui_config.train_cfg.run_id:
            return self.project_root / gui_config.train_cfg.run_root / gui_config.train_cfg.run_id / log_dir / "train.csv"
        return self.project_root / log_dir / "train.csv"

    def _resolve_project_path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.project_root / path

    def _current_run_output_dir(self) -> Path:
        gui_config = config_from_values(self.values)
        if gui_config.train_cfg.use_run_dir and gui_config.train_cfg.run_id:
            run_root = Path(gui_config.train_cfg.run_root)
            if not run_root.is_absolute():
                run_root = self.project_root / run_root
            return run_root / gui_config.train_cfg.run_id
        log_dir = Path(gui_config.train_cfg.log_dir)
        return log_dir if log_dir.is_absolute() else self.project_root / log_dir

    def _write_run_snapshots(self, command: list[str]) -> None:
        output_dir = self._current_run_output_dir()
        output_dir.mkdir(parents=True, exist_ok=True)
        save_gui_config(output_dir / "gui_config.json", config_from_values(self.values))
        write_command_file(output_dir / "command.txt", command)

    def _validate_checkpoints(self, show_success: bool = False) -> bool:
        if hasattr(self, "checkpoint_panel"):
            self.checkpoint_panel.set_values(self.values)
            reports = self.checkpoint_panel.refresh()
        else:
            reports = inspect_values(self.values, base_path=self.project_root)
        errors: list[str] = []
        warnings: list[str] = []
        for label, report in reports:
            errors.extend(f"{label}: {item}" for item in report.errors)
            warnings.extend(f"{label}: {item}" for item in report.warnings)
        if errors:
            QMessageBox.critical(self, "checkpoint 不兼容", "\n".join(errors))
            return False
        if warnings:
            QMessageBox.warning(self, "checkpoint 提示", "\n".join(warnings))
        elif show_success:
            QMessageBox.information(self, "checkpoint 有效", "已选择的 checkpoint 均通过基础兼容性检查。")
        return True


def main() -> None:
    app = QApplication([])
    window = TrainingMainWindow()
    window.show()
    app.exec()
