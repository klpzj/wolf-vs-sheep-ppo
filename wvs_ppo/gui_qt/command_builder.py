from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Mapping

from wvs_ppo.gui_qt.checkpoint_selection import resolve_latest_checkpoint_values
from wvs_ppo.gui_qt.config_model import config_from_values, values_from_config
from wvs_ppo.gui_qt.param_schema import PARAM_SPECS, ParamSpec


GAME_PARAM_KEYS = {
    "seed",
    "device",
    "wolf_checkpoint",
    "sheep_checkpoint",
    "rule_noise",
    "rule_avoidance_weight",
    "rule_chase_weight",
}
GAME_PARAM_GROUPS = {"env", "obs", "reward"}
MAP_JSON_LAYOUT_KEYS = {
    "width",
    "height",
    "obstacle_count",
    "obstacle_radius_min",
    "obstacle_radius_max",
    "min_spawn_distance",
    "spawn_margin",
}


def _is_empty_optional_string(spec: ParamSpec, value: object) -> bool:
    return spec.value_type is str and str(value or "") == "" and spec.default == ""


def _stringify(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def build_train_command(
    values: Mapping[str, object],
    project_root: str | Path | None = None,
    python_executable: str | None = None,
    include_defaults: bool = True,
) -> list[str]:
    root = Path(project_root) if project_root is not None else Path.cwd()
    resolved_values = resolve_latest_checkpoint_values(values, root)
    gui_config = config_from_values(resolved_values)
    normalized = values_from_config(gui_config)
    command = [python_executable or sys.executable, "-u", str(root / "scripts" / "train_ppo.py")]

    for spec in PARAM_SPECS:
        if spec.read_only or spec.cli_flag is None:
            continue
        value = normalized.get(spec.key, spec.default)
        if not include_defaults and value == spec.default:
            continue
        if _is_empty_optional_string(spec, value):
            continue

        if spec.cli_action == "store_true":
            if bool(value):
                command.append(spec.cli_flag)
        elif spec.cli_action == "store_false":
            if not bool(value):
                command.append(spec.cli_flag)
        elif spec.cli_action == "bool_optional":
            if bool(value):
                command.append(spec.cli_flag)
            elif spec.cli_false_flag:
                command.append(spec.cli_false_flag)
        else:
            command.extend([spec.cli_flag, _stringify(value)])
    return command


def build_game_command(
    values: Mapping[str, object],
    game_options: Mapping[str, object] | None = None,
    project_root: str | Path | None = None,
    python_executable: str | None = None,
    include_defaults: bool = True,
) -> list[str]:
    root = Path(project_root) if project_root is not None else Path.cwd()
    resolved_values = resolve_latest_checkpoint_values(values, root)
    gui_config = config_from_values(resolved_values)
    normalized = values_from_config(gui_config)
    options = dict(game_options or {})
    command = [python_executable or sys.executable, str(root / "scripts" / "play_game.py")]

    for key, flag in (
        ("config_json", "--config-json"),
        ("mode", "--mode"),
        ("wolf_source", "--wolf-source"),
        ("sheep_source", "--sheep-source"),
        ("fps", "--fps"),
        ("reset_delay_frames", "--reset-delay-frames"),
        ("map_json", "--map-json"),
    ):
        value = options.get(key)
        if value is not None and str(value).strip() != "":
            command.extend([flag, _stringify(value)])

    for key, flag in (("show_rays", "--show-rays"), ("show_trails", "--show-trails")):
        if key in options:
            command.append(flag if bool(options[key]) else f"--no-{flag[2:]}")

    for spec in PARAM_SPECS:
        if spec.read_only or spec.cli_flag is None:
            continue
        if spec.group not in GAME_PARAM_GROUPS and spec.key not in GAME_PARAM_KEYS:
            continue
        if options.get("map_json") and spec.key in MAP_JSON_LAYOUT_KEYS:
            continue
        value = normalized.get(spec.key, spec.default)
        if not include_defaults and value == spec.default:
            continue
        if _is_empty_optional_string(spec, value):
            continue

        if spec.cli_action == "store_true":
            if bool(value):
                command.append(spec.cli_flag)
        elif spec.cli_action == "store_false":
            if not bool(value):
                command.append(spec.cli_flag)
        elif spec.cli_action == "bool_optional":
            if bool(value):
                command.append(spec.cli_flag)
            elif spec.cli_false_flag:
                command.append(spec.cli_false_flag)
        else:
            command.extend([spec.cli_flag, _stringify(value)])
    return command


def command_to_string(command: list[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(command)
    return shlex.join(command)


def write_command_file(path: str | Path, command: list[str]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(command_to_string(command) + "\n", encoding="utf-8")
