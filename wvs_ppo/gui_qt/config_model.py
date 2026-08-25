from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from wvs_ppo.config import EnvConfig, ModelConfig, ObsConfig, PPOConfig, RewardConfig, TrainConfig, dataclass_from_dict
from wvs_ppo.gui_qt.param_schema import DEFAULT_VALUES, PARAM_SPECS, PARAMS_BY_KEY, ParamSpec
from wvs_ppo.run_ids import RUN_ID_AUTO, is_generated_run_id

DEFAULT_CONFIG_FILE = "gui_defaults.json"


def load_persistent_defaults(project_root: str | Path) -> dict[str, object]:
    """从项目根目录的持久化默认值文件加载配置，文件不存在则返回硬编码默认值。"""
    path = Path(project_root) / DEFAULT_CONFIG_FILE
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                merged = default_values()
                merged.update(data)
                if is_generated_run_id(merged.get("run_id")):
                    merged["run_id"] = RUN_ID_AUTO
                return merged
        except (json.JSONDecodeError, OSError):
            pass
    return default_values()


def save_persistent_defaults(values: Mapping[str, object], project_root: str | Path) -> None:
    """将当前面板值保存到项目根目录的持久化默认值文件。"""
    path = Path(project_root) / DEFAULT_CONFIG_FILE
    to_save = dict(values)
    if is_generated_run_id(to_save.get("run_id")):
        to_save["run_id"] = RUN_ID_AUTO
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_save, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )


@dataclass
class GuiConfig:
    env_cfg: EnvConfig
    obs_cfg: ObsConfig
    reward_cfg: RewardConfig
    model_cfg: ModelConfig
    ppo_cfg: PPOConfig
    train_cfg: TrainConfig
    wolf_checkpoint: str = ""
    sheep_checkpoint: str = ""
    use_latest_checkpoints: bool = False
    stop_file: str = ""


def default_values() -> dict[str, object]:
    return dict(DEFAULT_VALUES)


def coerce_value(spec: ParamSpec, value: object) -> object:
    if value is None:
        return "" if spec.value_type is str else spec.default
    if spec.value_type is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y", "on"}
        return bool(value)
    if spec.value_type is int:
        return int(value)
    if spec.value_type is float:
        return float(value)
    if spec.value_type is str:
        return str(value)
    return value


def values_from_config(gui_config: GuiConfig) -> dict[str, object]:
    values = default_values()
    sections: dict[str, dict[str, Any]] = {
        "EnvConfig": asdict(gui_config.env_cfg),
        "ObsConfig": asdict(gui_config.obs_cfg),
        "RewardConfig": asdict(gui_config.reward_cfg),
        "ModelConfig": asdict(gui_config.model_cfg),
        "PPOConfig": asdict(gui_config.ppo_cfg),
        "TrainConfig": asdict(gui_config.train_cfg),
    }
    for spec in PARAM_SPECS:
        if spec.config_class in sections and spec.key in sections[spec.config_class]:
            values[spec.key] = sections[spec.config_class][spec.key]
    values["seed"] = gui_config.train_cfg.seed
    values["use_latest_checkpoints"] = gui_config.use_latest_checkpoints
    values["wolf_checkpoint"] = gui_config.wolf_checkpoint
    values["sheep_checkpoint"] = gui_config.sheep_checkpoint
    values["stop_file"] = gui_config.stop_file
    return values


def config_from_values(values: Mapping[str, object]) -> GuiConfig:
    merged = default_values()
    merged.update(values)
    coerced = {key: coerce_value(spec, merged.get(key)) for key, spec in PARAMS_BY_KEY.items()}

    sections: dict[str, dict[str, object]] = {
        "EnvConfig": {},
        "ObsConfig": {},
        "RewardConfig": {},
        "ModelConfig": {},
        "PPOConfig": {},
        "TrainConfig": {},
    }
    for spec in PARAM_SPECS:
        if spec.read_only or spec.config_class not in sections:
            continue
        sections[spec.config_class][spec.key] = coerced[spec.key]

    if "learning_rate" in sections["PPOConfig"]:
        sections["PPOConfig"]["learning_rate"] = coerced["learning_rate"]
    if "seed" in coerced:
        sections["TrainConfig"]["seed"] = coerced["seed"]
        sections["EnvConfig"]["seed"] = coerced["seed"]

    env_cfg = dataclass_from_dict(EnvConfig, sections["EnvConfig"])
    obs_cfg = dataclass_from_dict(ObsConfig, sections["ObsConfig"])
    reward_cfg = dataclass_from_dict(RewardConfig, sections["RewardConfig"])
    model_cfg = dataclass_from_dict(ModelConfig, sections["ModelConfig"])
    ppo_cfg = dataclass_from_dict(PPOConfig, sections["PPOConfig"])
    train_cfg = dataclass_from_dict(TrainConfig, sections["TrainConfig"])
    return GuiConfig(
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        model_cfg=model_cfg,
        ppo_cfg=ppo_cfg,
        train_cfg=train_cfg,
        wolf_checkpoint=str(coerced.get("wolf_checkpoint") or ""),
        sheep_checkpoint=str(coerced.get("sheep_checkpoint") or ""),
        use_latest_checkpoints=bool(coerced.get("use_latest_checkpoints")),
        stop_file=str(coerced.get("stop_file") or ""),
    )


def config_to_json_dict(gui_config: GuiConfig) -> dict[str, object]:
    return {
        "EnvConfig": asdict(gui_config.env_cfg),
        "ObsConfig": asdict(gui_config.obs_cfg),
        "RewardConfig": asdict(gui_config.reward_cfg),
        "ModelConfig": asdict(gui_config.model_cfg),
        "PPOConfig": asdict(gui_config.ppo_cfg),
        "TrainConfig": asdict(gui_config.train_cfg),
        "Checkpoints": {
            "use_latest": gui_config.use_latest_checkpoints,
            "wolf": gui_config.wolf_checkpoint,
            "sheep": gui_config.sheep_checkpoint,
        },
        "Runtime": {
            "stop_file": gui_config.stop_file,
        },
    }


def config_from_json_dict(data: Mapping[str, object]) -> GuiConfig:
    nested = data.get("configs")
    if isinstance(nested, Mapping):
        data = nested

    def section(name: str) -> dict[str, Any]:
        value = data.get(name, {})
        return dict(value) if isinstance(value, Mapping) else {}

    ppo_data = section("PPOConfig")
    if "lr" in ppo_data and "learning_rate" not in ppo_data:
        ppo_data["learning_rate"] = ppo_data["lr"]
    checkpoints = section("Checkpoints")
    runtime = section("Runtime")
    return GuiConfig(
        env_cfg=dataclass_from_dict(EnvConfig, section("EnvConfig")),
        obs_cfg=dataclass_from_dict(ObsConfig, section("ObsConfig")),
        reward_cfg=dataclass_from_dict(RewardConfig, section("RewardConfig")),
        model_cfg=dataclass_from_dict(ModelConfig, section("ModelConfig")),
        ppo_cfg=dataclass_from_dict(PPOConfig, ppo_data),
        train_cfg=dataclass_from_dict(TrainConfig, section("TrainConfig")),
        wolf_checkpoint=str(checkpoints.get("wolf") or ""),
        sheep_checkpoint=str(checkpoints.get("sheep") or ""),
        use_latest_checkpoints=bool(checkpoints.get("use_latest") or checkpoints.get("use_latest_checkpoints")),
        stop_file=str(runtime.get("stop_file") or ""),
    )


def load_gui_config(path: str | Path) -> GuiConfig:
    return config_from_json_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def save_gui_config(path: str | Path, gui_config: GuiConfig) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(config_to_json_dict(gui_config), indent=2, sort_keys=True), encoding="utf-8")


def validate_values(values: Mapping[str, object], base_path: str | Path | None = None) -> tuple[list[str], list[str]]:
    from wvs_ppo.gui_qt.checkpoint_selection import resolve_latest_checkpoint_values
    from wvs_ppo.runners.train import validate_configs

    gui_config = config_from_values(resolve_latest_checkpoint_values(values, base_path))
    return validate_configs(
        gui_config.env_cfg,
        gui_config.obs_cfg,
        gui_config.reward_cfg,
        gui_config.model_cfg,
        gui_config.ppo_cfg,
        gui_config.train_cfg,
        gui_config.wolf_checkpoint or None,
        gui_config.sheep_checkpoint or None,
    )
