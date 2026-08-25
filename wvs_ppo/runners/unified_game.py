"""
Unified Game Launcher — merges the settings panel (from the training GUI)
into the game program as the main interface.

Default configuration is loaded from `gui_defaults.json` (saved by the training
panel), so the training panel's current configuration is inherited automatically.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pygame

from wvs_ppo.config import EnvConfig, ModelConfig, ObsConfig, PPOConfig, RenderConfig, RewardConfig, TrainConfig
from wvs_ppo.env import WolfVsSheepPPOEnv
from wvs_ppo.env.maps import load_manual_map
from wvs_ppo.gui_qt.config_model import config_from_values, load_persistent_defaults, values_from_config
from wvs_ppo.gui_qt.param_schema import PARAMS_BY_KEY, ParamSpec, specs_for_group
from wvs_ppo.render import PygameViewer
from wvs_ppo.render.pygame_viewer import REF_WORLD_WIDTH, SIDEBAR_WIDTH, WINDOW_WIDTH, WINDOW_HEIGHT
from wvs_ppo.render.pygame_ui import (
    Button,
    Checkbox,
    Colors,
    Dropdown,
    Label,
    ScrollArea,
    TabBar,
    TabPage,
    TextInput,
)
from wvs_ppo.rl import PPOAgent
from wvs_ppo.selfplay.policies import random_action_batch, rule_action_batch


# ── mode constants ──────────────────────────────────────────────────────────

MODE_KEYS = {
    "AI vs AI": "ai-vs-ai",
    "Human Wolf vs AI Sheep": "human-wolf",
    "AI Wolf vs Human Sheep": "human-sheep",
    "Human vs Human": "human-vs-human",
}
SOURCE_CHOICES = ("checkpoint", "rule", "random")
RULE_KEYS = ("rule_noise", "rule_avoidance_weight", "rule_chase_weight", "device")


# ── helpers ─────────────────────────────────────────────────────────────────

def _fmt(v: float) -> str:
    return f"{v:.4f}".rstrip("0").rstrip(".")


def _random_action(rng: np.random.Generator) -> np.ndarray:
    return random_action_batch(1, rng)[0]


def _zero_action() -> np.ndarray:
    return np.zeros(2, dtype=np.float32)


def _actor_label(is_player: bool, ckpt: str | None, src: str) -> str:
    if is_player:
        return "human"
    if src == "rule":
        return "rule"
    if src == "random":
        return "random"
    if ckpt:
        return f"AI: {Path(ckpt).name}"
    return "random AI"


def _format_action(action: object) -> str:
    vec = np.asarray(action, dtype=np.float32).reshape(-1)
    if vec.size < 2:
        return "[ 0.00, 0.00]"
    return f"[{vec[0]:+.2f},{vec[1]:+.2f}]"


# ── value store (bridge between UI widgets and config dataclasses) ───────────

class ConfigStore:
    """Holds all editable values, loaded from gui_defaults.json."""

    def __init__(self, project_root: str | Path):
        self.values: dict[str, object] = load_persistent_defaults(project_root)
        self.project_root = Path(project_root)

    def get(self, key: str, default: object = None) -> object:
        return self.values.get(key, default)

    def set(self, key: str, value: object) -> None:
        spec = PARAMS_BY_KEY.get(key)
        if spec and spec.value_type is bool:
            self.values[key] = bool(value)
        else:
            self.values[key] = value

    def gui_config(self):
        return config_from_values(self.values)


# ── settings panel builder ──────────────────────────────────────────────────

FONT_LABEL = "Bahnschrift"
FONT_SIZE = 14
ROW_H = 28
LABEL_W = 180
INPUT_W = 200
MARGIN_X = 16
GAP = 6


def _label_text(spec: ParamSpec) -> str:
    return spec.label_zh


def _build_config_widgets(
    x: int, y: int,
    specs: list[ParamSpec] | tuple[ParamSpec, ...],
    store: ConfigStore,
    col_width: int = 0,
) -> list:
    """Build (Label, Widget) pairs for the given parameter specs."""
    widgets: list = []
    cy = y
    font = pygame.font.SysFont(FONT_LABEL, FONT_SIZE)
    inner_w = col_width or (WINDOW_WIDTH - MARGIN_X * 2 - 20)
    label_w = min(LABEL_W, inner_w // 2 - GAP)
    input_w = max(80, inner_w - label_w - GAP)

    for spec in specs:
        if spec.read_only:
            continue
        # Label
        lbl = Label(
            MARGIN_X, cy, label_w, ROW_H,
            text=_label_text(spec),
            font=font,
            color=Colors.TEXT,
        )
        # Value widget
        val = str(store.get(spec.key, spec.default))
        if spec.value_type is bool:
            w = Checkbox(
                MARGIN_X + label_w + GAP, cy,
                text="",
                font=font,
                checked=bool(store.get(spec.key, spec.default)),
                on_change=lambda v, k=spec.key: store.set(k, v),
            )
        elif spec.choices:
            w = Dropdown(
                MARGIN_X + label_w + GAP, cy, input_w, ROW_H,
                choices=[str(c) for c in spec.choices],
                selected=str(store.get(spec.key, spec.default)),
                font=font,
                on_change=lambda v, k=spec.key: store.set(k, v),
            )
        else:
            is_num = spec.value_type in (int, float)
            w = TextInput(
                MARGIN_X + label_w + GAP, cy, input_w, ROW_H,
                text=val,
                font=font,
                numeric=is_num,
                on_change=lambda v, k=spec.key: store.set(k, v),
            )
        widgets.append((lbl, w))
        cy += ROW_H + GAP
    return widgets


def _widgets_from_tuples(pairs: list) -> list:
    """Flatten (label, widget) pairs into a widget list."""
    result = []
    for label, widget in pairs:
        result.append(label)
        result.append(widget)
    return result


# ── the unified game application ────────────────────────────────────────────

class UnifiedGameApp:
    """
    Main application that shows the settings panel as the default interface.
    When the user clicks "Start Game", the game begins in the same window.
    After the game ends, it returns to the settings panel.
    """

    def __init__(self, project_root: str | Path | None = None):
        pygame.init()
        pygame.font.init()

        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]

        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Wolf vs Sheep PPO — Unified")
        self.clock = pygame.time.Clock()
        self.running = True
        self.mode: str = "settings"  # "settings" or "game"

        # Config store (loads gui_defaults.json automatically).
        self.store = ConfigStore(self.project_root)

        # Game-mode specific state.
        self._game_state: dict[str, Any] = {}

        # Build settings UI.
        self._build_settings_ui()

    # ── settings UI construction ──────────────────────────────────────────

    def _build_settings_ui(self) -> None:
        pg = pygame
        font14 = pg.font.SysFont(FONT_LABEL, FONT_SIZE)
        font16 = pg.font.SysFont(FONT_LABEL, FONT_SIZE + 2)
        font18b = pg.font.SysFont(FONT_LABEL, FONT_SIZE + 4, bold=True)

        self.settings_widgets: list = []
        self.settings_tabs: TabBar | None = None

        # ── Game page widgets ──
        game_widgets: list = []

        # Mode dropdown
        mode_label = Label(
            MARGIN_X, 50, LABEL_W, ROW_H,
            text="模式 Mode", font=font14, color=Colors.TEXT,
        )
        mode_dropdown = Dropdown(
            MARGIN_X + LABEL_W + GAP, 50, INPUT_W, ROW_H,
            choices=list(MODE_KEYS),
            selected="Human Wolf vs AI Sheep",
            font=font14,
        )
        game_widgets.extend([mode_label, mode_dropdown])

        # Wolf source
        ws_label = Label(
            MARGIN_X, 50 + (ROW_H + GAP) * 1, LABEL_W, ROW_H,
            text="狼来源 Wolf source", font=font14, color=Colors.TEXT,
        )
        ws_dropdown = Dropdown(
            MARGIN_X + LABEL_W + GAP, 50 + (ROW_H + GAP) * 1, INPUT_W, ROW_H,
            choices=list(SOURCE_CHOICES),
            selected="checkpoint",
            font=font14,
        )
        game_widgets.extend([ws_label, ws_dropdown])

        # Sheep source
        ss_label = Label(
            MARGIN_X, 50 + (ROW_H + GAP) * 2, LABEL_W, ROW_H,
            text="羊来源 Sheep source", font=font14, color=Colors.TEXT,
        )
        ss_dropdown = Dropdown(
            MARGIN_X + LABEL_W + GAP, 50 + (ROW_H + GAP) * 2, INPUT_W, ROW_H,
            choices=list(SOURCE_CHOICES),
            selected="checkpoint",
            font=font14,
        )
        game_widgets.extend([ss_label, ss_dropdown])

        # Wolf checkpoint
        wolf_ckpt_label = Label(
            MARGIN_X, 50 + (ROW_H + GAP) * 3, LABEL_W, ROW_H,
            text="狼 Checkpoint", font=font14, color=Colors.TEXT,
        )
        wolf_ckpt_text = TextInput(
            MARGIN_X + LABEL_W + GAP, 50 + (ROW_H + GAP) * 3, INPUT_W, ROW_H,
            text=str(self.store.get("wolf_checkpoint", "")),
            font=font14,
            on_change=lambda v: self.store.set("wolf_checkpoint", v),
        )
        self.wolf_ckpt_text = wolf_ckpt_text
        game_widgets.extend([wolf_ckpt_label, wolf_ckpt_text])

        # Sheep checkpoint
        sheep_ckpt_label = Label(
            MARGIN_X, 50 + (ROW_H + GAP) * 4, LABEL_W, ROW_H,
            text="羊 Checkpoint", font=font14, color=Colors.TEXT,
        )
        sheep_ckpt_text = TextInput(
            MARGIN_X + LABEL_W + GAP, 50 + (ROW_H + GAP) * 4, INPUT_W, ROW_H,
            text=str(self.store.get("sheep_checkpoint", "")),
            font=font14,
            on_change=lambda v: self.store.set("sheep_checkpoint", v),
        )
        self.sheep_ckpt_text = sheep_ckpt_text
        game_widgets.extend([sheep_ckpt_label, sheep_ckpt_text])

        # Seed
        seed_label = Label(
            MARGIN_X, 50 + (ROW_H + GAP) * 5, LABEL_W, ROW_H,
            text="随机种子 Seed", font=font14, color=Colors.TEXT,
        )
        seed_text = TextInput(
            MARGIN_X + LABEL_W + GAP, 50 + (ROW_H + GAP) * 5, INPUT_W, ROW_H,
            text=str(self.store.get("seed", 42)),
            font=font14, numeric=True,
            on_change=lambda v: self.store.set("seed", v),
        )
        game_widgets.extend([seed_label, seed_text])

        # FPS
        fps_label = Label(
            MARGIN_X, 50 + (ROW_H + GAP) * 6, LABEL_W, ROW_H,
            text="FPS", font=font14, color=Colors.TEXT,
        )
        fps_text = TextInput(
            MARGIN_X + LABEL_W + GAP, 50 + (ROW_H + GAP) * 6, INPUT_W, ROW_H,
            text=str(self.store.get("fps", 60)),
            font=font14, numeric=True,
        )
        self.fps_text = fps_text
        game_widgets.extend([fps_label, fps_text])

        # Reset delay
        rd_label = Label(
            MARGIN_X, 50 + (ROW_H + GAP) * 7, LABEL_W, ROW_H,
            text="重置延迟(帧)", font=font14, color=Colors.TEXT,
        )
        rd_text = TextInput(
            MARGIN_X + LABEL_W + GAP, 50 + (ROW_H + GAP) * 7, INPUT_W, ROW_H,
            text=str(self.store.get("reset_delay_frames", 45)),
            font=font14, numeric=True,
        )
        self.rd_text = rd_text
        game_widgets.extend([rd_label, rd_text])

        # Show rays checkbox
        rays_cb = Checkbox(
            MARGIN_X, 50 + (ROW_H + GAP) * 8,
            text="显示传感器射线 Show sensor rays",
            font=font14,
            checked=bool(self.store.get("show_rays", True)),
        )
        game_widgets.append(rays_cb)

        # Show trails checkbox
        trails_cb = Checkbox(
            MARGIN_X + 180, 50 + (ROW_H + GAP) * 8,
            text="显示轨迹 Show trails",
            font=font14,
            checked=bool(self.store.get("show_trails", True)),
        )
        game_widgets.append(trails_cb)

        # Start/Stop buttons
        start_btn_y = 50 + (ROW_H + GAP) * 10
        start_btn = Button(
            MARGIN_X, start_btn_y, 140, 36,
            text="▶ Start Game",
            font=font18b,
            primary=True,
            on_click=self._on_start_game,
        )
        self.start_btn = start_btn
        game_widgets.append(start_btn)

        # Status label
        self.status_label = Label(
            MARGIN_X, start_btn_y + 44, WINDOW_WIDTH - MARGIN_X * 2, 22,
            text="Ready",
            font=font14,
            color=Colors.TEXT_DIM,
        )
        game_widgets.append(self.status_label)

        # ── Environment / Observation / Reward pages ──
        env_specs = [s for s in specs_for_group("env")]
        obs_specs = [s for s in specs_for_group("obs")]
        reward_specs = [s for s in specs_for_group("reward")]

        def _make_scroll_page(title: str, specs_list: list[ParamSpec]) -> TabPage:
            pairs = _build_config_widgets(MARGIN_X, 50, specs_list, self.store)
            ww = _widgets_from_tuples(pairs)
            return TabPage(title, ww)

        # ── TabBar ──
        tab_y = 10
        tab_h = WINDOW_HEIGHT - tab_y - 10
        pages = [
            TabPage("Game", game_widgets),
            _make_scroll_page("Environment", env_specs),
            _make_scroll_page("Observation", obs_specs),
            _make_scroll_page("Reward", reward_specs),
        ]

        self.settings_tabs = TabBar(
            0, tab_y, WINDOW_WIDTH, tab_h,
            pages=pages,
            font=font16,
        )

    # ── event handlers ─────────────────────────────────────────────────────

    def _on_start_game(self) -> None:
        """Switch from settings mode to game mode."""
        try:
            fps = int(self.fps_text.text) if hasattr(self, "fps_text") else 60
            reset_delay = int(self.rd_text.text) if hasattr(self, "rd_text") else 45
            show_rays = True
            show_trails = True
            mode_key = "Human Wolf vs AI Sheep"
            # Find the mode dropdown
            for w in self.settings_tabs.current_widgets if self.settings_tabs else []:
                if isinstance(w, Dropdown) and w._choices and "AI" in w.selected:
                    mode_key = w.selected
                    break
            mode = MODE_KEYS.get(mode_key, "human-wolf")
        except (ValueError, AttributeError):
            self.status_label.text = "Invalid settings"
            return

        self._start_game_internal(
            mode=mode,
            fps=fps,
            reset_delay_frames=reset_delay,
            show_rays=show_rays,
            show_trails=show_trails,
        )

    def _start_game_internal(
        self,
        mode: str,
        fps: int,
        reset_delay_frames: int,
        show_rays: bool,
        show_trails: bool,
    ) -> None:
        """Internal method to start the game loop."""
        store = self.store
        gui_config = store.gui_config()

        env_cfg = gui_config.env_cfg
        obs_cfg = gui_config.obs_cfg
        reward_cfg = gui_config.reward_cfg
        wolf_checkpoint = str(store.get("wolf_checkpoint", ""))
        sheep_checkpoint = str(store.get("sheep_checkpoint", ""))
        seed = int(store.get("seed", 42))
        wolf_source = "checkpoint"
        sheep_source = "checkpoint"
        rule_noise = float(store.get("rule_noise", 0.05))
        rule_avoidance_weight = float(store.get("rule_avoidance_weight", 1.0))
        rule_chase_weight = float(store.get("rule_chase_weight", 1.0))
        device = str(store.get("device", "auto"))

        wolf_is_player = mode in {"human-wolf", "human-vs-human"}
        sheep_is_player = mode in {"human-sheep", "human-vs-human"}

        # Build environment.
        env = WolfVsSheepPPOEnv(env_cfg, reward_cfg, obs_cfg, seed=seed)
        env.reset(seed=seed)
        viewer = PygameViewer(env_cfg, RenderConfig(fps=fps, show_rays=show_rays, show_trails=show_trails))

        # Load agents.
        wolf_agent = (
            PPOAgent.from_checkpoint(wolf_checkpoint, device=device, load_optimizer=False)
            if wolf_checkpoint and wolf_source == "checkpoint"
            else None
        )
        sheep_agent = (
            PPOAgent.from_checkpoint(sheep_checkpoint, device=device, load_optimizer=False)
            if sheep_checkpoint and sheep_source == "checkpoint"
            else None
        )

        expected_obs_shape = tuple(env.observation_shape)
        for role, agent, src in (
            ("wolf", wolf_agent, wolf_source),
            ("sheep", sheep_agent, sheep_source),
        ):
            if agent is not None and src == "checkpoint":
                if tuple(agent.obs_shape) != expected_obs_shape:
                    self.status_label.text = f"{role} checkpoint obs_shape mismatch!"
                    viewer.close()
                    return

        rng = np.random.default_rng(seed)
        total_wolf = 0.0
        total_sheep = 0.0
        episode = 1
        paused = False
        done_cooldown = 0
        last_result = "ready"
        last_info = {"step_count": 0, "distance": env.world.distance()}
        wolf_action = _zero_action()
        sheep_action = _zero_action()
        wolf_actor = _actor_label(wolf_source == "human", wolf_checkpoint, wolf_source)
        sheep_actor = _actor_label(sheep_source == "human", sheep_checkpoint, sheep_source)

        def reset_episode(result: str = "reset") -> None:
            nonlocal obs, total_wolf, total_sheep, last_result, last_info, wolf_action, sheep_action, done_cooldown
            obs = env.reset()
            viewer.reset_trails()
            total_wolf = 0.0
            total_sheep = 0.0
            last_result = result
            last_info = {"step_count": 0, "distance": env.world.distance()}
            wolf_action = _zero_action()
            sheep_action = _zero_action()
            done_cooldown = 0

        obs = env.reset()

        # Game loop
        game_running = True
        exit_reason = "normal"
        try:
            while game_running and not viewer.closed:
                # Process pygame events (including viewer events).
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        game_running = False
                        exit_reason = "quit"
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            game_running = False
                            exit_reason = "esc"
                        elif event.key == pygame.K_SPACE:
                            paused = not paused
                        elif event.key == pygame.K_r:
                            reset_episode("manual reset")
                            paused = False
                        elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                            viewer.set_fps(int(viewer.render_config.fps) + 10)
                        elif event.key == pygame.K_h:
                            viewer.show_help = not viewer.show_help
                        elif event.key == pygame.K_t:
                            viewer.render_config.show_trails = not bool(viewer.render_config.show_trails)
                            if not viewer.render_config.show_trails:
                                viewer.reset_trails()
                        elif event.key == pygame.K_y:
                            viewer.render_config.show_rays = not bool(viewer.render_config.show_rays)

                if not game_running:
                    break

                status = "paused" if paused else "running"
                if done_cooldown > 0:
                    done_cooldown -= 1
                    import math
                    seconds = math.ceil(done_cooldown / max(1, int(viewer.render_config.fps)))
                    status = f"{last_result}; next in {seconds}s"
                    if done_cooldown <= 0:
                        episode += 1
                        reset_episode("ready")
                        status = "running"
                elif not paused:
                    if wolf_is_player:
                        wolf_action = viewer.action_from_keyboard("wolf")
                    elif wolf_source == "checkpoint" and wolf_agent is not None:
                        wolf_action, _, _ = wolf_agent.act(obs["wolf"], deterministic=True)
                    elif wolf_source == "rule":
                        wolf_action = rule_action_batch(
                            obs["wolf"][None, ...], "wolf", rng,
                            noise=rule_noise, avoidance_weight=rule_avoidance_weight, chase_weight=rule_chase_weight,
                        )[0]
                    else:
                        wolf_action = _random_action(rng)

                    if sheep_is_player:
                        sheep_action = viewer.action_from_keyboard("sheep")
                    elif sheep_source == "checkpoint" and sheep_agent is not None:
                        sheep_action, _, _ = sheep_agent.act(obs["sheep"], deterministic=True)
                    elif sheep_source == "rule":
                        sheep_action = rule_action_batch(
                            obs["sheep"][None, ...], "sheep", rng,
                            noise=rule_noise, avoidance_weight=rule_avoidance_weight, chase_weight=rule_chase_weight,
                        )[0]
                    else:
                        sheep_action = _random_action(rng)

                    obs, rewards, done, info = env.step({"wolf": wolf_action, "sheep": sheep_action})
                    total_wolf += rewards["wolf"]
                    total_sheep += rewards["sheep"]
                    last_info = info
                    if done:
                        last_result = str(info["result"])
                        status = f"done: {last_result}"
                        done_cooldown = max(0, int(reset_delay_frames))
                        print(
                            f"episode={episode} result={info['result']} steps={info['step_count']} "
                            f"wolf_return={total_wolf:.2f} sheep_return={total_sheep:.2f}"
                        )
                        if done_cooldown == 0:
                            episode += 1
                            reset_episode("ready")
                            status = "running"

                viewer.draw(
                    env.render_state(),
                    f"Seed {seed} | Space pause | R reset | Esc quit",
                    stats={
                        "mode": mode,
                        "episode": episode,
                        "status": status,
                        "step": last_info.get("step_count", 0),
                        "fps": int(viewer.render_config.fps),
                        "wolf_return": total_wolf,
                        "sheep_return": total_sheep,
                        "distance": last_info.get("distance", 0.0),
                        "last_result": last_result,
                        "wolf_actor": wolf_actor,
                        "sheep_actor": sheep_actor,
                        "wolf_action": _format_action(wolf_action),
                        "sheep_action": _format_action(sheep_action),
                    },
                )

                self.clock.tick(120)  # Keep UI responsive during game.

        finally:
            viewer.close()

        # Return to settings mode.
        self.status_label.text = f"Game exited ({exit_reason})" if exit_reason != "quit" else "Game closed"

    # ── main loop ──────────────────────────────────────────────────────────

    def run(self) -> None:
        """Main application loop — settings panel is the default view."""
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif self.settings_tabs:
                    self.settings_tabs.handle_event(event)

            # Clear screen.
            self.screen.fill(Colors.BG)

            # Draw settings panel.
            if self.settings_tabs:
                self.settings_tabs.draw(self.screen)

            # Always draw status at bottom.
            if hasattr(self, "status_label"):
                self.status_label.draw(self.screen)

            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()


def main() -> None:
    app = UnifiedGameApp()
    app.run()


if __name__ == "__main__":
    main()
