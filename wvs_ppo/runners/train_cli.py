from __future__ import annotations

import argparse
import base64
import curses
import queue
import subprocess
import sys
import threading
import time
import unicodedata
from collections import deque
from pathlib import Path
from typing import Iterable, Mapping

from wvs_ppo.gui_qt.checkpoint_selection import find_latest_checkpoints
from wvs_ppo.gui_qt.checkpoint_inspector import CheckpointReport, inspect_checkpoint
from wvs_ppo.gui_qt.command_builder import build_train_command, command_to_string, write_command_file
from wvs_ppo.gui_qt.config_model import (
    coerce_value,
    config_from_values,
    load_gui_config,
    load_persistent_defaults,
    save_gui_config,
    save_persistent_defaults,
    validate_values,
    values_from_config,
)
from wvs_ppo.gui_qt.param_schema import GROUP_LABELS, PARAMS_BY_KEY, ParamSpec, specs_for_group
from wvs_ppo.gui_qt.presets import REWARD_PRESETS, TRAINING_PRESETS, apply_preset
from wvs_ppo.run_ids import RUN_ID_AUTO, make_run_id, should_refresh_run_id
from wvs_ppo.runners.train import training_config_hash


MAX_LOG_LINES = 400
MAX_QUEUED_OUTPUT_LINES = 2000
CLEARABLE_CHECKPOINT_PATH_KEYS = {
    "wolf_checkpoint",
    "sheep_checkpoint",
    "wolf_opponent_checkpoint",
    "sheep_opponent_checkpoint",
}


def _char_width(char: str) -> int:
    if unicodedata.combining(char):
        return 0
    return 2 if unicodedata.east_asian_width(char) in {"F", "W"} else 1


def _display_width(text: str) -> int:
    return sum(_char_width(char) for char in text)


def _clip_display(text: str, width: int) -> str:
    if width <= 0:
        return ""
    result: list[str] = []
    used = 0
    for char in str(text).replace("\t", "    "):
        char_width = _char_width(char)
        if used + char_width > width:
            break
        result.append(char)
        used += char_width
    return "".join(result)


def _wrap_display(
    text: str,
    width: int,
    subsequent_indent: str = "",
    max_lines: int | None = None,
) -> list[str]:
    if width <= 0:
        return [""]
    wrapped: list[str] = []
    indent_width = _display_width(subsequent_indent)
    for raw_line in (str(text).replace("\t", "    ").splitlines() or [""]):
        current = ""
        current_width = 0
        for char in raw_line:
            char_width = _char_width(char)
            if current and current_width + char_width > width:
                wrapped.append(current)
                if max_lines is not None and len(wrapped) >= max_lines:
                    return wrapped
                current = subsequent_indent
                current_width = min(indent_width, width)
            if not current and char_width > width:
                wrapped.append(char)
                if max_lines is not None and len(wrapped) >= max_lines:
                    return wrapped
                continue
            current += char
            current_width += char_width
        wrapped.append(current)
        if max_lines is not None and len(wrapped) >= max_lines:
            return wrapped
    return wrapped or [""]


def osc52_clipboard_sequence(text: str) -> str:
    encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
    return f"\033]52;c;{encoded}\a"


def inspect_training_checkpoints(
    values: Mapping[str, object],
    base_path: str | Path | None = None,
) -> list[tuple[str, CheckpointReport]]:
    from wvs_ppo.gui_qt.checkpoint_selection import resolve_latest_checkpoint_values

    gui_config = config_from_values(resolve_latest_checkpoint_values(values, base_path))
    config_hash = training_config_hash(
        gui_config.env_cfg,
        gui_config.obs_cfg,
        gui_config.reward_cfg,
        gui_config.model_cfg,
        gui_config.ppo_cfg,
    )
    expected_shape = (gui_config.obs_cfg.token_count, gui_config.obs_cfg.token_feature_dim)
    candidates = (
        ("init wolf", gui_config.wolf_checkpoint, "wolf"),
        ("init sheep", gui_config.sheep_checkpoint, "sheep"),
        ("wolf opponent", gui_config.train_cfg.wolf_opponent_checkpoint, "wolf"),
        ("sheep opponent", gui_config.train_cfg.sheep_opponent_checkpoint, "sheep"),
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


class TerminalTrainingPanel:
    def __init__(self, project_root: str | Path | None = None, persist: bool = True) -> None:
        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
        self.persist = bool(persist)
        self.values = load_persistent_defaults(self.project_root)
        if should_refresh_run_id(self.values.get("run_id")):
            self.values["run_id"] = make_run_id()
        self.groups = [group for group in GROUP_LABELS if specs_for_group(group)]
        self.group_idx = 0
        self.row_idx_by_group = {group: 0 for group in self.groups}
        self.scroll_idx_by_group = {group: 0 for group in self.groups}
        self.status = "idle"
        self.log_lines: deque[str] = deque(maxlen=MAX_LOG_LINES)
        self.output_queue: queue.Queue[str] = queue.Queue()
        self.process: subprocess.Popen[str] | None = None
        self.reader_thread: threading.Thread | None = None
        self.stop_file: Path | None = None
        self.stop_requested = False
        self.force_requested = False
        self.last_exit_code: int | None = None
        self.toolbar_hitboxes: list[tuple[int, int, int, str]] = []

    def run(self, stdscr: curses.window) -> None:
        curses.curs_set(0)
        curses.use_default_colors()
        stdscr.keypad(True)
        stdscr.nodelay(True)
        try:
            curses.mousemask(curses.BUTTON1_CLICKED | curses.BUTTON1_RELEASED | curses.BUTTON1_PRESSED)
            curses.mouseinterval(0)
        except curses.error:
            pass
        self._append_log("Terminal training panel ready.")
        try:
            while True:
                self._drain_process_output()
                self._draw(stdscr)
                key = stdscr.getch()
                if key == -1:
                    time.sleep(0.05)
                    continue
                if self._handle_key(stdscr, key):
                    break
        finally:
            curses.curs_set(0)

    def dry_run_command(self) -> list[str]:
        return self._command()

    def apply_named_preset(self, name: str) -> None:
        if name not in TRAINING_PRESETS:
            raise ValueError(f"unknown training preset: {name}")
        self.values = apply_preset(self.values, TRAINING_PRESETS[name])
        self._persist_values()

    def _handle_key(self, stdscr: curses.window, key: int) -> bool:
        group = self._current_group()
        specs = self._current_specs()
        if key == curses.KEY_MOUSE:
            return self._handle_mouse(stdscr)
        if key in (ord("q"), ord("Q")):
            return self._request_quit()
        if key in (curses.KEY_UP, ord("k")):
            self.row_idx_by_group[group] = max(0, self.row_idx_by_group[group] - 1)
        elif key in (curses.KEY_DOWN, ord("j")):
            self.row_idx_by_group[group] = min(max(0, len(specs) - 1), self.row_idx_by_group[group] + 1)
        elif key in (curses.KEY_LEFT, ord("h")):
            self.group_idx = (self.group_idx - 1) % len(self.groups)
        elif key in (curses.KEY_RIGHT, ord("l"), ord("\t")):
            self.group_idx = (self.group_idx + 1) % len(self.groups)
        elif key in (curses.KEY_NPAGE,):
            self.row_idx_by_group[group] = min(max(0, len(specs) - 1), self.row_idx_by_group[group] + 10)
        elif key in (curses.KEY_PPAGE,):
            self.row_idx_by_group[group] = max(0, self.row_idx_by_group[group] - 10)
        elif key in (curses.KEY_ENTER, 10, 13):
            self._edit_selected(stdscr)
        elif key == ord(" "):
            self._toggle_or_cycle_selected(step=1)
        elif key == ord("["):
            self._toggle_or_cycle_selected(step=-1)
        elif key == ord("]"):
            self._toggle_or_cycle_selected(step=1)
        elif key in (ord("p"), ord("P")):
            self._choose_preset(stdscr, TRAINING_PRESETS, "training preset")
        elif key in (ord("r"), ord("R")):
            self._choose_preset(stdscr, REWARD_PRESETS, "reward preset")
        elif key in (ord("v"), ord("V")):
            self._validate_all()
        elif key in (ord("s"), ord("S")):
            self._save_config(stdscr)
        elif key in (ord("o"), ord("O")):
            self._load_config(stdscr)
        elif key in (ord("c"), ord("C")):
            self._copy_command()
        elif key in (ord("y"), ord("Y")):
            self._copy_selected_value()
        elif key in (ord("t"), ord("T")):
            self._start_training()
        elif key in (ord("g"), ord("G")):
            self._request_stop()
        elif key in (ord("x"), ord("X")):
            self._force_stop()
        return False

    def _draw(self, stdscr: curses.window) -> None:
        stdscr.erase()
        height, width = stdscr.getmaxyx()
        if height < 18 or width < 70:
            self._add(stdscr, 0, 0, "Terminal is too small. Use at least 70x18.", width)
            stdscr.refresh()
            return

        left_w = min(28, max(20, width // 4))
        state = "RUNNING" if self.process is not None else "IDLE"
        title = f"Wolf vs Sheep PPO terminal training panel | {state} | {self.status}"
        header_lines = self._draw_header(stdscr, 0, width, title, f"Project: {self.project_root}", max_lines=5)
        footer_h = self._toolbar_height(width)
        available_after_header = max(1, height - header_lines - footer_h)
        log_h = max(5, min(height // 3, available_after_header - 4))
        main_top = header_lines
        main_bottom = height - log_h - footer_h - 1
        log_top = main_bottom + 1
        footer_top = height - footer_h

        self._draw_groups(stdscr, main_top, main_bottom, left_w)
        self._draw_params(stdscr, main_top, main_bottom, left_w + 1, width - left_w - 1)
        self._draw_logs(stdscr, log_top, log_h, width)
        self._draw_toolbar(stdscr, footer_top, width)
        stdscr.refresh()

    def _draw_header(
        self,
        stdscr: curses.window,
        top: int,
        width: int,
        title: str,
        project: str,
        max_lines: int,
    ) -> int:
        title_line_count = max(1, max_lines - 2)
        lines = _wrap_display(title, width, max_lines=title_line_count)
        for idx, line in enumerate(lines):
            self._add(stdscr, top + idx, 0, line, width, curses.A_REVERSE)
        project_lines = _wrap_display(project, width, max_lines=max(1, max_lines - len(lines)))
        for idx, line in enumerate(project_lines):
            self._add(stdscr, top + len(lines) + idx, 0, line, width)
        return len(lines) + len(project_lines)

    @staticmethod
    def _toolbar_button_rows() -> tuple[tuple[tuple[str, str], ...], ...]:
        return (
            (
                ("编辑 Enter", "edit"),
                ("训练预设 P", "training_preset"),
                ("奖励预设 R", "reward_preset"),
                ("验证配置 V", "validate"),
                ("保存配置 S", "save"),
            ),
            (
                ("加载配置 O", "load"),
                ("复制命令 C", "copy_command"),
                ("复制当前值 Y", "copy_value"),
                ("开始训练 T", "start"),
            ),
            (
                ("优雅停止 G", "graceful_stop"),
                ("强制停止 X", "force_stop"),
                ("退出 Q", "quit"),
            ),
        )

    def _draw_toolbar(self, stdscr: curses.window, top: int, width: int) -> None:
        self.toolbar_hitboxes = []
        row_idx = 0
        x = 0
        for buttons in self._toolbar_button_rows():
            for label, action in buttons:
                text = f"[{label}]"
                text_width = _display_width(text)
                if x > 0 and x + text_width >= width:
                    row_idx += 1
                    x = 0
                y = top + row_idx
                self._add(stdscr, y, x, text, width - x, curses.A_REVERSE)
                self.toolbar_hitboxes.append((y, x, x + text_width, action))
                x += text_width + 1
            if x > 0:
                row_idx += 1
                x = 0
        for clear_idx in range(row_idx, self._toolbar_height(width)):
            self._add(stdscr, top + clear_idx, 0, " " * max(0, width - 1), width, curses.A_REVERSE)

    def _toolbar_height(self, width: int) -> int:
        rows = 0
        x = 0
        for buttons in self._toolbar_button_rows():
            for label, _action in buttons:
                text_width = _display_width(f"[{label}]")
                if x > 0 and x + text_width >= width:
                    rows += 1
                    x = 0
                x += text_width + 1
            if x > 0:
                rows += 1
                x = 0
        return max(1, rows)

    def _handle_mouse(self, stdscr: curses.window) -> bool:
        try:
            _mouse_id, x, y, _z, state = curses.getmouse()
        except curses.error:
            return False
        click_states = curses.BUTTON1_CLICKED | curses.BUTTON1_RELEASED | curses.BUTTON1_PRESSED
        if not state & click_states:
            return False
        for button_y, x0, x1, action in self.toolbar_hitboxes:
            if y == button_y and x0 <= x < x1:
                return self._run_toolbar_action(stdscr, action)
        return False

    def _run_toolbar_action(self, stdscr: curses.window, action: str) -> bool:
        if action == "edit":
            self._edit_selected(stdscr)
        elif action == "training_preset":
            self._choose_preset(stdscr, TRAINING_PRESETS, "training preset")
        elif action == "reward_preset":
            self._choose_preset(stdscr, REWARD_PRESETS, "reward preset")
        elif action == "validate":
            self._validate_all()
        elif action == "save":
            self._save_config(stdscr)
        elif action == "load":
            self._load_config(stdscr)
        elif action == "copy_command":
            self._copy_command()
        elif action == "copy_value":
            self._copy_selected_value()
        elif action == "start":
            self._start_training()
        elif action == "graceful_stop":
            self._request_stop()
        elif action == "force_stop":
            self._force_stop()
        elif action == "quit":
            return self._request_quit()
        return False

    def _request_quit(self) -> bool:
        if self.process is not None:
            self.status = "training is running; stop it before exiting"
            return False
        return True

    def _draw_groups(self, stdscr: curses.window, top: int, bottom: int, width: int) -> None:
        self._add(stdscr, top, 0, "Groups", width, curses.A_BOLD)
        row = top + 1
        for idx, group in enumerate(self.groups):
            if row >= bottom:
                break
            label = GROUP_LABELS[group]
            prefix = ">" if idx == self.group_idx else " "
            attr = curses.A_REVERSE if idx == self.group_idx else curses.A_NORMAL
            self._add(stdscr, row, 0, f"{prefix} {label}", width, attr)
            row += 1

    def _draw_params(self, stdscr: curses.window, top: int, bottom: int, x: int, width: int) -> None:
        group = self._current_group()
        specs = self._current_specs()
        selected = self.row_idx_by_group[group]
        visible_rows = max(1, bottom - top - 3)
        scroll = self.scroll_idx_by_group[group]
        if selected < scroll:
            scroll = selected
        elif selected >= scroll + visible_rows:
            scroll = selected - visible_rows + 1
        self.scroll_idx_by_group[group] = scroll

        header = f"{GROUP_LABELS[group]} ({selected + 1}/{len(specs)})"
        self._add(stdscr, top, x, header, width, curses.A_BOLD)
        help_line = ""
        if specs:
            current = specs[selected]
            help_line = current.help_zh
            if current.risk_zh:
                help_line = f"{help_line} Risk: {current.risk_zh}"
        help_lines = _wrap_display(help_line, width, subsequent_indent="  ", max_lines=2)
        for idx, line in enumerate(help_lines):
            self._add(stdscr, top + 1 + idx, x, line, width)

        row = top + 1 + len(help_lines) + 1
        for idx in range(scroll, len(specs)):
            if row >= bottom:
                break
            spec = specs[idx]
            marker = ">" if idx == selected else " "
            value = self._value_text(spec)
            readonly = " [ro]" if spec.read_only else ""
            choice = " [choice]" if spec.choices else ""
            prefix = f"{marker} {spec.label_zh} ({spec.key}){readonly}{choice}: "
            text = f"{prefix}{value}"
            attr = curses.A_REVERSE if idx == selected else curses.A_NORMAL
            indent = " " * _display_width(prefix)
            lines = _wrap_display(text, width, subsequent_indent=indent, max_lines=3)
            for line in lines:
                if row >= bottom:
                    break
                self._add(stdscr, row, x, line, width, attr)
                row += 1

    def _draw_logs(self, stdscr: curses.window, top: int, height: int, width: int) -> None:
        self._add(stdscr, top, 0, "Live log", width, curses.A_BOLD)
        lines = self._visible_log_lines(max(0, height - 1), width)
        for idx in range(height - 1):
            self._add(stdscr, top + 1 + idx, 0, lines[idx] if idx < len(lines) else "", width)

    def _visible_log_lines(self, line_count: int, width: int) -> list[str]:
        if line_count <= 0:
            return []
        visible: deque[str] = deque(maxlen=line_count)
        for line in self.log_lines:
            for wrapped in _wrap_display(line, width):
                visible.append(wrapped)
        return list(visible)

    def _edit_selected(self, stdscr: curses.window) -> None:
        spec = self._selected_spec()
        if spec is None or spec.read_only:
            return
        if spec.value_type is bool or spec.choices:
            self._toggle_or_cycle_selected(step=1)
            return
        current = str(self.values.get(spec.key, spec.default))
        text = self._prompt(
            stdscr,
            f"{spec.key}",
            current,
            allow_empty=spec.key in CLEARABLE_CHECKPOINT_PATH_KEYS,
        )
        if text is None:
            return
        try:
            value = coerce_value(spec, text)
        except (TypeError, ValueError) as exc:
            self.status = f"invalid value for {spec.key}: {exc}"
            return
        self.values[spec.key] = value
        self._persist_values()
        self.status = f"updated {spec.key}"

    def _toggle_or_cycle_selected(self, step: int) -> None:
        spec = self._selected_spec()
        if spec is None or spec.read_only:
            return
        if spec.value_type is bool:
            self.values[spec.key] = not bool(self.values.get(spec.key, spec.default))
            self.status = f"updated {spec.key}"
            self._persist_values()
            if spec.key == "use_latest_checkpoints" and bool(self.values[spec.key]):
                self._select_latest_checkpoints()
            return
        if not spec.choices:
            return
        choices = list(spec.choices)
        current = self.values.get(spec.key, spec.default)
        try:
            idx = choices.index(current)
        except ValueError:
            idx = next((i for i, item in enumerate(choices) if str(item) == str(current)), 0)
        self.values[spec.key] = choices[(idx + step) % len(choices)]
        self.status = f"updated {spec.key}"
        self._persist_values()

    def _choose_preset(
        self,
        stdscr: curses.window,
        presets: Mapping[str, Mapping[str, object]],
        label: str,
    ) -> None:
        names = list(presets)
        self._append_log(f"Available {label}s:")
        for idx, name in enumerate(names, start=1):
            self._append_log(f"  {idx}. {name}")
        choice = self._prompt(stdscr, f"{label} name/index", "1")
        if choice is None:
            return
        selected: str | None = None
        if choice.isdigit() and 1 <= int(choice) <= len(names):
            selected = names[int(choice) - 1]
        elif choice in presets:
            selected = choice
        if selected is None:
            self.status = f"unknown {label}: {choice}"
            return
        self.values = apply_preset(self.values, presets[selected])
        self._persist_values()
        self.status = f"applied {label}: {selected}"
        self._append_log(self.status)

    def _validate_all(self) -> bool:
        errors, warnings = validate_values(self.values, base_path=self.project_root)
        for label, report in inspect_training_checkpoints(self.values, self.project_root):
            errors.extend(f"{label}: {item}" for item in report.errors)
            warnings.extend(f"{label}: {item}" for item in report.warnings)
        if errors:
            self.status = "validation failed"
            self._append_log("Validation errors:")
            for item in errors:
                self._append_log(f"  ERROR: {item}")
            return False
        if warnings:
            self.status = "validation passed with warnings"
            self._append_log("Validation warnings:")
            for item in warnings:
                self._append_log(f"  WARN: {item}")
        else:
            self.status = "validation passed"
            self._append_log("Validation passed.")
        return True

    def _save_config(self, stdscr: curses.window) -> None:
        default = self._current_run_output_dir() / "gui_config.json"
        raw_path = self._prompt(stdscr, "save config path", str(default))
        if raw_path is None:
            return
        try:
            save_gui_config(self._resolve_project_path(raw_path), config_from_values(self.values))
        except OSError as exc:
            self.status = f"save failed: {exc}"
            return
        self.status = f"saved config: {raw_path}"
        self._append_log(self.status)

    def _load_config(self, stdscr: curses.window) -> None:
        raw_path = self._prompt(stdscr, "open config path", str(self.project_root / "gui_config.json"))
        if raw_path is None:
            return
        try:
            gui_config = load_gui_config(self._resolve_project_path(raw_path))
        except (OSError, ValueError) as exc:
            self.status = f"load failed: {exc}"
            return
        self.values = values_from_config(gui_config)
        if should_refresh_run_id(self.values.get("run_id")):
            self.values["run_id"] = RUN_ID_AUTO
        self._persist_values()
        self.status = f"loaded config: {raw_path}"
        self._append_log(self.status)

    def _select_latest_checkpoints(self) -> bool:
        latest = find_latest_checkpoints(self.values, self.project_root)
        if not latest:
            self.status = "no wolf/sheep checkpoints found"
            self._append_log(self.status)
            return False
        changed: list[str] = []
        for role, key in (("wolf", "wolf_checkpoint"), ("sheep", "sheep_checkpoint")):
            path = latest.get(role)
            if path is None:
                continue
            self.values[key] = str(path)
            changed.append(f"{role}: {path.name}")
        self._persist_values()
        self.status = "selected latest checkpoints"
        self._append_log("Selected latest checkpoints: " + ", ".join(changed))
        return bool(changed)

    def _copy_command(self) -> None:
        try:
            command = command_to_string(self._command())
        except Exception as exc:  # noqa: BLE001 - display-only guard.
            self.status = f"command unavailable: {exc}"
            return
        self._copy_text_to_clipboard(command)
        self.status = "command copied with OSC 52"
        self._append_log(self.status)

    def _copy_selected_value(self) -> None:
        spec = self._selected_spec()
        if spec is None:
            return
        value = self._value_text(spec)
        self._copy_text_to_clipboard(value)
        self.status = f"copied {spec.key} value with OSC 52"
        self._append_log(f"Copied value for {spec.key}: {value}")

    def _copy_text_to_clipboard(self, text: str) -> None:
        try:
            sys.stdout.write(osc52_clipboard_sequence(text))
            sys.stdout.flush()
        except OSError as exc:
            self.status = f"clipboard copy failed: {exc}"

    def _start_training(self) -> None:
        if self.process is not None:
            self.status = "training is already running"
            return
        self._ensure_run_id()
        self._ensure_stop_file()
        if bool(self.values.get("use_latest_checkpoints")):
            if not self._select_latest_checkpoints():
                return
        self._persist_values()
        if not self._validate_all():
            return
        stop_file = self.stop_file
        if stop_file and stop_file.exists():
            stop_file.unlink()

        try:
            command = self._command()
            self._write_run_snapshots(command)
            self.process = subprocess.Popen(
                command,
                cwd=self.project_root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            self.process = None
            self.status = f"start failed: {exc}"
            return

        self.stop_requested = False
        self.force_requested = False
        self.last_exit_code = None
        self._append_log("training started")
        self.reader_thread = threading.Thread(target=self._read_process_output, daemon=True)
        self.reader_thread.start()
        self.status = "training running"

    def _request_stop(self) -> None:
        if self.process is None:
            self.status = "no training process"
            return
        self._ensure_stop_file()
        assert self.stop_file is not None
        self.stop_file.parent.mkdir(parents=True, exist_ok=True)
        self.stop_file.write_text("stop\n", encoding="utf-8")
        self.stop_requested = True
        self.status = f"graceful stop requested via {self.stop_file}"
        self._append_log(self.status)

    def _force_stop(self) -> None:
        if self.process is None:
            self.status = "no training process"
            return
        self.process.kill()
        self.force_requested = True
        self.status = "force stop sent"
        self._append_log(self.status)

    def _read_process_output(self) -> None:
        process = self.process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            if self.output_queue.qsize() >= MAX_QUEUED_OUTPUT_LINES:
                try:
                    self.output_queue.get_nowait()
                except queue.Empty:
                    pass
            self.output_queue.put(line.rstrip("\n"))

    def _drain_process_output(self) -> None:
        while True:
            try:
                line = self.output_queue.get_nowait()
            except queue.Empty:
                break
            self._append_log(line)
            if line.startswith("update="):
                self.status = line

        if self.process is not None:
            exit_code = self.process.poll()
            if exit_code is not None:
                self.last_exit_code = int(exit_code)
                self.process = None
                self.reader_thread = None
                self.status = "training finished" if exit_code == 0 else f"training exited with code {exit_code}"
                self._append_log(f"[process exited with code {exit_code}]")

    def _command(self) -> list[str]:
        return build_train_command(self.values, project_root=self.project_root)

    def _write_run_snapshots(self, command: list[str]) -> None:
        output_dir = self._current_run_output_dir()
        output_dir.mkdir(parents=True, exist_ok=True)
        save_gui_config(output_dir / "gui_config.json", config_from_values(self.values))
        write_command_file(output_dir / "command.txt", command)

    def _ensure_run_id(self) -> None:
        run_id = str(self.values.get("run_id") or "").strip()
        if should_refresh_run_id(run_id):
            self.values["run_id"] = make_run_id()

    def _ensure_stop_file(self) -> None:
        if not self.values.get("stop_file"):
            self.values["stop_file"] = str(Path(".runtime") / "stop_train.flag")
        self.stop_file = self._resolve_project_path(str(self.values["stop_file"]))

    def _current_run_output_dir(self) -> Path:
        gui_config = config_from_values(self.values)
        if gui_config.train_cfg.use_run_dir and gui_config.train_cfg.run_id:
            run_root = Path(gui_config.train_cfg.run_root)
            if not run_root.is_absolute():
                run_root = self.project_root / run_root
            return run_root / gui_config.train_cfg.run_id
        log_dir = Path(gui_config.train_cfg.log_dir)
        return log_dir if log_dir.is_absolute() else self.project_root / log_dir

    def _resolve_project_path(self, value: str | Path) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.project_root / path

    def _persist_values(self) -> None:
        if self.persist:
            save_persistent_defaults(self.values, self.project_root)

    def _current_group(self) -> str:
        return self.groups[self.group_idx]

    def _current_specs(self) -> tuple[ParamSpec, ...]:
        return specs_for_group(self._current_group())

    def _selected_spec(self) -> ParamSpec | None:
        specs = self._current_specs()
        if not specs:
            return None
        group = self._current_group()
        self.row_idx_by_group[group] = min(self.row_idx_by_group[group], len(specs) - 1)
        return specs[self.row_idx_by_group[group]]

    def _value_text(self, spec: ParamSpec) -> str:
        value = self.values.get(spec.key, spec.default)
        if spec.value_type is bool:
            return "true" if bool(value) else "false"
        return str(value)

    @staticmethod
    def _prompt_value(value: str, default: str, allow_empty: bool = False) -> str:
        text = value.strip()
        if text or allow_empty:
            return text
        return default

    def _prompt(
        self,
        stdscr: curses.window,
        prompt: str,
        default: str = "",
        allow_empty: bool = False,
    ) -> str | None:
        height, width = stdscr.getmaxyx()
        if allow_empty and default:
            prompt_text = f"{prompt} [{default}; empty clears]: "
        else:
            prompt_text = f"{prompt} [{default}]: " if default else f"{prompt}: "
        prompt_text = prompt_text[-max(1, width - 2) :]
        curses.curs_set(1)
        stdscr.nodelay(False)
        curses.noecho()
        buffer: list[str] = []
        try:
            while True:
                stdscr.move(height - 1, 0)
                stdscr.clrtoeol()
                value = "".join(buffer)
                visible = (prompt_text + value)[-max(1, width - 1) :]
                self._add(stdscr, height - 1, 0, visible, width)
                cursor_x = min(width - 1, len(prompt_text) + len(value))
                stdscr.move(height - 1, cursor_x)
                ch = stdscr.get_wch()
                if ch in ("\n", "\r"):
                    return self._prompt_value(value, default, allow_empty)
                if ch == "\x1b":
                    return None
                if ch in ("\x03", "\x04"):
                    return None
                if ch == "\x15":
                    buffer.clear()
                    continue
                if ch == "\x17":
                    while buffer and buffer[-1].isspace():
                        buffer.pop()
                    while buffer and not buffer[-1].isspace():
                        buffer.pop()
                    continue
                if ch in ("\b", "\x7f"):
                    if buffer:
                        buffer.pop()
                    continue
                if isinstance(ch, int):
                    if ch in (curses.KEY_BACKSPACE, curses.KEY_DC):
                        if buffer:
                            buffer.pop()
                    continue
                if isinstance(ch, str) and ch.isprintable():
                    buffer.append(ch)
        finally:
            stdscr.nodelay(True)
            curses.noecho()
            curses.curs_set(0)

    def _append_log(self, text: str) -> None:
        parts = str(text).splitlines() or [""]
        for part in parts:
            self.log_lines.append(part)

    @staticmethod
    def _add(stdscr: curses.window, y: int, x: int, text: str, width: int, attr: int = curses.A_NORMAL) -> None:
        if width <= 0:
            return
        clipped = _clip_display(str(text), max(0, width - 1))
        try:
            stdscr.addnstr(y, x, clipped, max(0, width - 1), attr)
        except curses.error:
            pass


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Terminal training panel for Wolf vs Sheep PPO")
    parser.add_argument("--project-root", default=None, help="Project root containing scripts/train_ppo.py.")
    parser.add_argument("--no-persist", action="store_true", help="Do not update gui_defaults.json while editing.")
    parser.add_argument("--preset", choices=tuple(TRAINING_PRESETS), default=None, help="Apply a training preset on startup.")
    parser.add_argument("--dry-run-command", action="store_true", help="Print the generated train command and exit.")
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    panel = TerminalTrainingPanel(project_root=args.project_root, persist=not args.no_persist)
    if args.preset:
        panel.apply_named_preset(args.preset)
    if args.dry_run_command:
        print(command_to_string(panel.dry_run_command()))
        return
    curses.wrapper(panel.run)


if __name__ == "__main__":
    main()
