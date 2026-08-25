from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np
import torch

from wvs_ppo.config import EnvConfig, ModelConfig, ObsConfig, PPOConfig, RewardConfig, TrainConfig
from wvs_ppo.env.maps import load_manual_map
from wvs_ppo.gui_qt.config_model import config_from_values, load_persistent_defaults
from wvs_ppo.rl import PPOAgent
from wvs_ppo.runners.play import format_action
from wvs_ppo.selfplay import random_action_batch, rule_action_batch
from wvs_ppo.types import ACTION_DIM, Role
from wvs_ppo.web_game.adapters import GameEnvAdapter, make_game_env_adapter
from wvs_ppo.web_game.serialize import json_safe, render_state_to_json

GameMode = Literal["ai-vs-ai", "human-wolf", "human-sheep", "human-vs-human"]
ActorSource = Literal["human", "checkpoint", "rule", "random"]


MODE_LABELS: dict[str, str] = {
    "ai-vs-ai": "AI vs AI",
    "human-wolf": "Human Wolf vs AI Sheep",
    "human-sheep": "AI Wolf vs Human Sheep",
    "human-vs-human": "Human vs Human",
}


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _action_vec(value: object) -> np.ndarray:
    vec = np.asarray(value, dtype=np.float32).reshape(-1)
    result = np.zeros(ACTION_DIM, dtype=np.float32)
    result[: min(ACTION_DIM, vec.size)] = vec[:ACTION_DIM]
    norm = float(np.linalg.norm(result))
    if norm > 1.0:
        result /= norm
    return result


def _latest_checkpoint(project_root: Path, role: Role) -> Path | None:
    candidates: list[Path] = []
    for folder in (project_root / "checkpoints" / role, project_root / "runs"):
        if folder.exists():
            candidates.extend(folder.rglob(f"{role}_ppo_update_*.pt"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _actor_label(is_player: bool, checkpoint_path: str, source: str) -> str:
    if is_player:
        return "human"
    if source == "rule":
        return "rule"
    if source == "random":
        return "random"
    if checkpoint_path:
        return f"AI: {Path(checkpoint_path).name}"
    return "random AI"


@dataclass
class WebGameConfig:
    mode: GameMode = "human-wolf"
    wolf_source: ActorSource = "checkpoint"
    sheep_source: ActorSource = "checkpoint"
    wolf_checkpoint: str = ""
    sheep_checkpoint: str = ""
    backend: str = "python"
    native_env_threads: int = 1
    device: str = "auto"
    fps: int = 60
    reset_delay_frames: int = 45
    show_rays: bool = True
    show_trails: bool = True
    trail_length: int = 44
    seed: int = 42
    map_json: str = ""
    env_config: EnvConfig = field(default_factory=EnvConfig)
    obs_config: ObsConfig = field(default_factory=ObsConfig)
    reward_config: RewardConfig = field(default_factory=RewardConfig)
    model_config: ModelConfig = field(default_factory=ModelConfig)
    ppo_config: PPOConfig = field(default_factory=PPOConfig)
    train_config: TrainConfig = field(default_factory=TrainConfig)


def default_web_config(project_root: str | Path | None = None) -> WebGameConfig:
    root = Path(project_root) if project_root is not None else _default_project_root()
    values = load_persistent_defaults(root)
    wolf = _latest_checkpoint(root, "wolf")
    sheep = _latest_checkpoint(root, "sheep")
    if wolf is not None:
        values["wolf_checkpoint"] = str(wolf)
    if sheep is not None:
        values["sheep_checkpoint"] = str(sheep)
    gui_config = config_from_values(values)
    device = str(gui_config.train_cfg.device)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    return WebGameConfig(
        wolf_checkpoint=gui_config.wolf_checkpoint,
        sheep_checkpoint=gui_config.sheep_checkpoint,
        backend=str(gui_config.train_cfg.env_backend or "python"),
        native_env_threads=int(gui_config.train_cfg.native_env_threads),
        device=device,
        seed=int(gui_config.train_cfg.seed),
        env_config=gui_config.env_cfg,
        obs_config=gui_config.obs_cfg,
        reward_config=gui_config.reward_cfg,
        model_config=gui_config.model_cfg,
        ppo_config=gui_config.ppo_cfg,
        train_config=gui_config.train_cfg,
    )


def _coerce_bool(value: object, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "y"}
    return bool(value)


def _section_update(base: object, updates: object, cls: type) -> object:
    if not isinstance(updates, Mapping):
        return base
    data = asdict(base)
    for key, value in updates.items():
        if key in data and value is not None:
            data[key] = value
    return cls(**data)


def config_from_payload(payload: Mapping[str, object], base: WebGameConfig) -> WebGameConfig:
    cfg = WebGameConfig(
        mode=base.mode,
        wolf_source=base.wolf_source,
        sheep_source=base.sheep_source,
        wolf_checkpoint=base.wolf_checkpoint,
        sheep_checkpoint=base.sheep_checkpoint,
        backend=base.backend,
        native_env_threads=base.native_env_threads,
        device=base.device,
        fps=base.fps,
        reset_delay_frames=base.reset_delay_frames,
        show_rays=base.show_rays,
        show_trails=base.show_trails,
        trail_length=base.trail_length,
        seed=base.seed,
        map_json=base.map_json,
        env_config=base.env_config,
        obs_config=base.obs_config,
        reward_config=base.reward_config,
        model_config=base.model_config,
        ppo_config=base.ppo_config,
        train_config=base.train_config,
    )
    if "mode" in payload:
        mode = str(payload["mode"])
        if mode in MODE_LABELS:
            cfg.mode = mode  # type: ignore[assignment]
    for attr in ("wolf_source", "sheep_source"):
        if attr in payload:
            value = str(payload[attr])
            if value in {"checkpoint", "rule", "random", "human"}:
                setattr(cfg, attr, value)
    for attr in ("wolf_checkpoint", "sheep_checkpoint", "backend", "device", "map_json"):
        if attr in payload and payload[attr] is not None:
            setattr(cfg, attr, str(payload[attr]))
    for attr in ("fps", "reset_delay_frames", "native_env_threads", "seed", "trail_length"):
        if attr in payload and payload[attr] is not None:
            setattr(cfg, attr, int(payload[attr]))
    if "show_rays" in payload:
        cfg.show_rays = _coerce_bool(payload.get("show_rays"), cfg.show_rays)
    if "show_trails" in payload:
        cfg.show_trails = _coerce_bool(payload.get("show_trails"), cfg.show_trails)
    cfg.env_config = _section_update(cfg.env_config, payload.get("env_config"), EnvConfig)  # type: ignore[assignment]
    cfg.obs_config = _section_update(cfg.obs_config, payload.get("obs_config"), ObsConfig)  # type: ignore[assignment]
    cfg.reward_config = _section_update(cfg.reward_config, payload.get("reward_config"), RewardConfig)  # type: ignore[assignment]
    if cfg.map_json:
        cfg.env_config = load_manual_map(cfg.map_json, cfg.env_config)
    cfg.env_config = EnvConfig(**{**asdict(cfg.env_config), "seed": int(cfg.seed)})
    cfg.train_config = TrainConfig(**{**asdict(cfg.train_config), "seed": int(cfg.seed), "device": cfg.device})
    return cfg


class GameSession:
    def __init__(self, project_root: str | Path | None = None):
        self.project_root = Path(project_root) if project_root is not None else _default_project_root()
        self.config = default_web_config(self.project_root)
        self.env: GameEnvAdapter | None = None
        self.obs: dict[Role, np.ndarray] | None = None
        self.rng = np.random.default_rng(self.config.seed)
        self.wolf_agent: PPOAgent | None = None
        self.sheep_agent: PPOAgent | None = None
        self.human_actions: dict[Role, np.ndarray] = {
            "wolf": np.zeros(ACTION_DIM, dtype=np.float32),
            "sheep": np.zeros(ACTION_DIM, dtype=np.float32),
        }
        self.last_actions: dict[Role, np.ndarray] = {
            "wolf": np.zeros(ACTION_DIM, dtype=np.float32),
            "sheep": np.zeros(ACTION_DIM, dtype=np.float32),
        }
        self.total_wolf = 0.0
        self.total_sheep = 0.0
        self.episode = 1
        self.paused = False
        self.started = False
        self.done_cooldown = 0
        self.last_result = "ready"
        self.last_info: dict[str, object] = {"step_count": 0, "distance": 0.0}
        self.error: str | None = None
        self._trail_points: dict[Role, list[list[float]]] = {"wolf": [], "sheep": []}
        self.configure({})

    def configure(self, payload: Mapping[str, object]) -> None:
        self.config = config_from_payload(payload, self.config)
        self.error = None
        self.rng = np.random.default_rng(self.config.seed)
        self._build_env()
        self._load_agents()
        self.reset_episode("ready", keep_episode=False)
        self.started = True
        self.paused = False

    def _build_env(self) -> None:
        if self.env is not None:
            self.env.close()
        self.env = make_game_env_adapter(
            self.config.backend,
            self.config.env_config,
            self.config.reward_config,
            self.config.obs_config,
            self.config.seed,
            native_env_threads=self.config.native_env_threads,
        )

    def _load_agents(self) -> None:
        assert self.env is not None
        self.wolf_agent = self._load_agent("wolf", self.config.wolf_source, self.config.wolf_checkpoint)
        self.sheep_agent = self._load_agent("sheep", self.config.sheep_source, self.config.sheep_checkpoint)
        expected_shape = tuple(self.env.observation_shape)
        for role, agent in (("wolf", self.wolf_agent), ("sheep", self.sheep_agent)):
            if agent is not None and tuple(agent.obs_shape) != expected_shape:
                self.error = (
                    f"{role} checkpoint obs_shape {tuple(agent.obs_shape)} does not match game obs_shape {expected_shape}"
                )
                if role == "wolf":
                    self.wolf_agent = None
                else:
                    self.sheep_agent = None

    def _load_agent(self, role: Role, source: str, checkpoint: str) -> PPOAgent | None:
        if source != "checkpoint" or not checkpoint:
            return None
        path = Path(checkpoint).expanduser()
        if not path.is_absolute():
            path = self.project_root / path
        if not path.exists():
            self.error = f"{role} checkpoint does not exist: {path}"
            return None
        try:
            return PPOAgent.from_checkpoint(path, device=self.config.device, load_optimizer=False)
        except Exception as exc:
            self.error = f"failed to load {role} checkpoint: {exc}"
            return None

    def reset_episode(self, result: str = "reset", keep_episode: bool = True) -> None:
        assert self.env is not None
        self.obs = self.env.reset()
        self.total_wolf = 0.0
        self.total_sheep = 0.0
        self.done_cooldown = 0
        self.last_result = result
        self.last_info = {"step_count": 0, "distance": self._distance_from_render_state()}
        self.last_actions = {
            "wolf": np.zeros(ACTION_DIM, dtype=np.float32),
            "sheep": np.zeros(ACTION_DIM, dtype=np.float32),
        }
        self._trail_points = {"wolf": [], "sheep": []}
        if not keep_episode:
            self.episode = 1

    def set_input(self, role: Role, value: object) -> None:
        self.human_actions[role] = _action_vec(value)

    def command(self, name: str, value: object | None = None) -> None:
        if name == "pause":
            self.paused = not self.paused
        elif name == "reset":
            self.episode += 1
            self.reset_episode("manual reset")
            self.paused = False
        elif name == "set_fps" and value is not None:
            self.config.fps = max(5, min(240, int(value)))
        elif name == "toggle_rays":
            self.config.show_rays = not self.config.show_rays
        elif name == "toggle_trails":
            self.config.show_trails = not self.config.show_trails
            if not self.config.show_trails:
                self._trail_points = {"wolf": [], "sheep": []}

    def tick(self) -> None:
        if not self.started or self.paused or self.env is None or self.obs is None:
            return
        if self.done_cooldown > 0:
            self.done_cooldown -= 1
            if self.done_cooldown <= 0:
                self.episode += 1
                self.reset_episode("ready")
            return

        wolf_source, sheep_source = self._effective_sources()
        wolf_action = self._action_for_role("wolf", wolf_source, self.wolf_agent)
        sheep_action = self._action_for_role("sheep", sheep_source, self.sheep_agent)
        self.last_actions = {"wolf": wolf_action, "sheep": sheep_action}

        next_obs, rewards, done, info = self.env.step({"wolf": wolf_action, "sheep": sheep_action})
        self.obs = next_obs
        self.total_wolf += float(rewards["wolf"])
        self.total_sheep += float(rewards["sheep"])
        self.last_info = dict(info)
        if done:
            self.last_result = str(info.get("result", "done"))
            self.done_cooldown = max(0, int(self.config.reset_delay_frames))
            if self.done_cooldown == 0:
                self.episode += 1
                self.reset_episode("ready")

    def _effective_sources(self) -> tuple[str, str]:
        wolf_source = self.config.wolf_source
        sheep_source = self.config.sheep_source
        if self.config.mode in {"human-wolf", "human-vs-human"}:
            wolf_source = "human"  # type: ignore[assignment]
        if self.config.mode in {"human-sheep", "human-vs-human"}:
            sheep_source = "human"  # type: ignore[assignment]
        return wolf_source, sheep_source

    def _action_for_role(self, role: Role, source: str, agent: PPOAgent | None) -> np.ndarray:
        assert self.obs is not None
        if source == "human":
            return self.human_actions[role].astype(np.float32, copy=True)
        if source == "checkpoint" and agent is not None:
            action, _, _ = agent.act(self.obs[role], deterministic=True)
            return action.astype(np.float32, copy=False)
        if source == "rule":
            return rule_action_batch(
                self.obs[role][None, ...],
                role,
                self.rng,
                noise=float(self.config.train_config.rule_noise),
                avoidance_weight=float(self.config.train_config.rule_avoidance_weight),
                chase_weight=float(self.config.train_config.rule_chase_weight),
            )[0]
        return random_action_batch(1, self.rng)[0]

    def snapshot(self) -> dict[str, object]:
        assert self.env is not None
        render_state = self.env.render_state()
        self._record_trails(render_state)
        status = self._status()
        wolf_source, sheep_source = self._effective_sources()
        stats = {
            "mode": self.config.mode,
            "mode_label": MODE_LABELS.get(self.config.mode, self.config.mode),
            "episode": self.episode,
            "status": status,
            "step": self.last_info.get("step_count", 0),
            "fps": int(self.config.fps),
            "wolf_return": self.total_wolf,
            "sheep_return": self.total_sheep,
            "distance": self.last_info.get("distance", 0.0),
            "last_result": self.last_result,
            "wolf_actor": _actor_label(wolf_source == "human", self.config.wolf_checkpoint, wolf_source),
            "sheep_actor": _actor_label(sheep_source == "human", self.config.sheep_checkpoint, sheep_source),
            "wolf_action": format_action(self.last_actions["wolf"]),
            "sheep_action": format_action(self.last_actions["sheep"]),
            "backend": self.config.backend,
            "show_rays": self.config.show_rays,
            "show_trails": self.config.show_trails,
        }
        return {
            "type": "state",
            "time": time.time(),
            "render": render_state_to_json(
                render_state,
                width=int(self.config.env_config.width),
                height=int(self.config.env_config.height),
            ),
            "stats": json_safe(stats),
            "config": self.public_config(),
            "trails": self._trail_points if self.config.show_trails else {"wolf": [], "sheep": []},
            "error": self.error,
        }

    def _status(self) -> str:
        if self.error:
            return "error"
        if self.paused:
            return "paused"
        if self.done_cooldown > 0:
            seconds = int(np.ceil(self.done_cooldown / max(1, int(self.config.fps))))
            return f"{self.last_result}; next episode in {seconds}s"
        return "running" if self.started else "ready"

    def _record_trails(self, render_state: Mapping[str, object]) -> None:
        if not self.config.show_trails:
            return
        max_len = max(2, int(self.config.trail_length))
        for role in ("wolf", "sheep"):
            entity = render_state.get(role)
            pos: object
            if isinstance(entity, Mapping):
                pos = entity.get("pos", [0.0, 0.0])
            else:
                pos = getattr(entity, "pos", [0.0, 0.0])
            point = np.asarray(pos, dtype=np.float32).reshape(-1)
            if point.size < 2:
                continue
            item = [float(point[0]), float(point[1])]
            trail = self._trail_points[role]  # type: ignore[index]
            if not trail or float(np.linalg.norm(np.asarray(trail[-1]) - np.asarray(item))) >= 0.75:
                trail.append(item)
            if len(trail) > max_len:
                del trail[: len(trail) - max_len]

    def _distance_from_render_state(self) -> float:
        if self.env is None:
            return 0.0
        state = self.env.render_state()
        try:
            wolf = state["wolf"]
            sheep = state["sheep"]
            wolf_pos = np.asarray(wolf["pos"] if isinstance(wolf, Mapping) else wolf.pos, dtype=np.float32)
            sheep_pos = np.asarray(sheep["pos"] if isinstance(sheep, Mapping) else sheep.pos, dtype=np.float32)
            return float(np.linalg.norm(wolf_pos - sheep_pos))
        except Exception:
            return 0.0

    def public_config(self) -> dict[str, object]:
        return json_safe(
            {
                "mode": self.config.mode,
                "wolf_source": self.config.wolf_source,
                "sheep_source": self.config.sheep_source,
                "wolf_checkpoint": self.config.wolf_checkpoint,
                "sheep_checkpoint": self.config.sheep_checkpoint,
                "backend": self.config.backend,
                "native_env_threads": self.config.native_env_threads,
                "device": self.config.device,
                "fps": self.config.fps,
                "reset_delay_frames": self.config.reset_delay_frames,
                "show_rays": self.config.show_rays,
                "show_trails": self.config.show_trails,
                "trail_length": self.config.trail_length,
                "seed": self.config.seed,
                "map_json": self.config.map_json,
                "env_config": asdict(self.config.env_config),
                "obs_config": asdict(self.config.obs_config),
                "reward_config": asdict(self.config.reward_config),
            }
        )

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
        self.env = None


class InferenceSession:
    def __init__(self, project_root: str | Path | None = None):
        self.project_root = Path(project_root) if project_root is not None else _default_project_root()
        self.config = default_web_config(self.project_root)
        self.rng = np.random.default_rng(self.config.seed)
        self.wolf_agent: PPOAgent | None = None
        self.sheep_agent: PPOAgent | None = None
        self.error: str | None = None
        self.configure({})

    def configure(self, payload: Mapping[str, object]) -> None:
        self.config = config_from_payload(payload, self.config)
        self.error = None
        self.rng = np.random.default_rng(self.config.seed)
        self.wolf_agent = self._load_agent("wolf", self.config.wolf_source, self.config.wolf_checkpoint)
        self.sheep_agent = self._load_agent("sheep", self.config.sheep_source, self.config.sheep_checkpoint)

    def _load_agent(self, role: Role, source: str, checkpoint: str) -> PPOAgent | None:
        if source != "checkpoint" or not checkpoint:
            return None
        path = Path(checkpoint).expanduser()
        if not path.is_absolute():
            path = self.project_root / path
        if not path.exists():
            self.error = f"{role} checkpoint does not exist: {path}"
            return None
        try:
            return PPOAgent.from_checkpoint(path, device=self.config.device, load_optimizer=False)
        except Exception as exc:
            self.error = f"failed to load {role} checkpoint: {exc}"
            return None

    def action(self, role: Role, source: str, obs: object) -> dict[str, object]:
        action_source = str(source or "random")
        agent = self.wolf_agent if role == "wolf" else self.sheep_agent
        obs_array = np.asarray(obs, dtype=np.float32)
        expected_shape = (int(self.config.obs_config.token_count), int(self.config.obs_config.token_feature_dim))
        if obs_array.shape != expected_shape:
            obs_array = obs_array.reshape(expected_shape)
        if action_source == "checkpoint" and agent is not None:
            if tuple(agent.obs_shape) != tuple(expected_shape):
                self.error = (
                    f"{role} checkpoint obs_shape {tuple(agent.obs_shape)} does not match game obs_shape {expected_shape}"
                )
            else:
                action, _, _ = agent.act(obs_array, deterministic=True)
                return {"action": json_safe(_action_vec(action)), "source": "checkpoint", "error": self.error}
        if action_source == "rule":
            action = rule_action_batch(
                obs_array[None, ...],
                role,
                self.rng,
                noise=float(self.config.train_config.rule_noise),
                avoidance_weight=float(self.config.train_config.rule_avoidance_weight),
                chase_weight=float(self.config.train_config.rule_chase_weight),
            )[0]
            return {"action": json_safe(_action_vec(action)), "source": "rule", "error": self.error}
        action = random_action_batch(1, self.rng)[0]
        return {"action": json_safe(_action_vec(action)), "source": "random", "error": self.error}

    def public_config(self) -> dict[str, object]:
        return json_safe(
            {
                "mode": self.config.mode,
                "wolf_source": self.config.wolf_source,
                "sheep_source": self.config.sheep_source,
                "wolf_checkpoint": self.config.wolf_checkpoint,
                "sheep_checkpoint": self.config.sheep_checkpoint,
                "backend": self.config.backend,
                "native_env_threads": self.config.native_env_threads,
                "device": self.config.device,
                "fps": self.config.fps,
                "reset_delay_frames": self.config.reset_delay_frames,
                "show_rays": self.config.show_rays,
                "show_trails": self.config.show_trails,
                "trail_length": self.config.trail_length,
                "seed": self.config.seed,
                "map_json": self.config.map_json,
                "env_config": asdict(self.config.env_config),
                "obs_config": asdict(self.config.obs_config),
                "reward_config": asdict(self.config.reward_config),
            }
        )

    def close(self) -> None:
        self.wolf_agent = None
        self.sheep_agent = None
