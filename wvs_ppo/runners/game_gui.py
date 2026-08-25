from __future__ import annotations

import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Iterable

from wvs_ppo.gui_qt.command_builder import build_game_command, command_to_string
from wvs_ppo.gui_qt.config_model import (
    config_from_values,
    default_values,
    load_gui_config,
    load_persistent_defaults,
    save_gui_config,
    validate_values,
    values_from_config,
)
from wvs_ppo.gui_qt.param_schema import PARAMS_BY_KEY, ParamSpec, specs_for_group
from wvs_ppo.gui_qt.checkpoint_inspector import inspect_checkpoint
from wvs_ppo.runners.train import training_config_hash


MODE_CHOICES = {
    "AI vs AI": "ai-vs-ai",
    "Human Wolf vs AI Sheep": "human-wolf",
    "AI Wolf vs Human Sheep": "human-sheep",
    "Human vs Human": "human-vs-human",
}
SOURCE_CHOICES = ("checkpoint", "rule", "random")
GAME_GROUPS = ("env", "obs", "reward")
RULE_KEYS = ("rule_noise", "rule_avoidance_weight", "rule_chase_weight", "device")


class GameLauncherGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.project_root = Path(__file__).resolve().parents[2]
        self.process: subprocess.Popen[str] | None = None

        # Load persistent defaults from gui_defaults.json (saved by training panel).
        # Fall back to hard-coded defaults if the file does not exist.
        self.values = load_persistent_defaults(self.project_root)

        self.widgets: dict[str, tk.Widget] = {}
        self.string_vars: dict[str, tk.StringVar] = {}
        self.bool_vars: dict[str, tk.BooleanVar] = {}
        self.loaded_config_path = tk.StringVar(value="")

        latest_wolf = self._latest_checkpoint("wolf")
        latest_sheep = self._latest_checkpoint("sheep")
        if latest_wolf:
            self.values["wolf_checkpoint"] = str(latest_wolf)
        if latest_sheep:
            self.values["sheep_checkpoint"] = str(latest_sheep)

        self.mode_var = tk.StringVar(value="Human Wolf vs AI Sheep")
        self.wolf_source_var = tk.StringVar(value="checkpoint")
        self.sheep_source_var = tk.StringVar(value="checkpoint")
        self.fps_var = tk.StringVar(value="60")
        self.reset_delay_var = tk.StringVar(value="45")
        self.map_file_var = tk.StringVar(value="")
        self.show_rays_var = tk.BooleanVar(value=True)
        self.show_trails_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Ready")

        self.root.title("Wolf vs Sheep PPO Game GUI")
        self.root.geometry("1180x820")
        self.root.minsize(980, 720)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._build_ui()
        self._sync_widgets_from_values()
        self._refresh_command()
        self._poll_process()

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)

        header = ttk.Frame(main)
        header.pack(fill="x", pady=(0, 10))
        ttk.Label(header, text="Wolf vs Sheep PPO Game", font=("Segoe UI", 18, "bold")).pack(anchor="w")
        ttk.Label(header, textvariable=self.loaded_config_path).pack(anchor="w")

        notebook = ttk.Notebook(main)
        notebook.pack(fill="both", expand=True)
        notebook.add(self._build_game_page(notebook), text="Game")
        notebook.add(self._build_group_page(notebook, "env"), text="Environment")
        notebook.add(self._build_group_page(notebook, "obs"), text="Observation")
        notebook.add(self._build_group_page(notebook, "reward"), text="Reward")
        notebook.add(self._build_rule_page(notebook), text="Rule/Device")

        command_frame = ttk.LabelFrame(main, text="Command Preview", padding=8)
        command_frame.pack(fill="x", pady=(10, 0))
        self.command_text = tk.Text(command_frame, height=3, wrap="word")
        self.command_text.pack(fill="x")

        footer = ttk.Frame(main)
        footer.pack(fill="x", pady=(10, 0))
        ttk.Label(footer, textvariable=self.status_var).pack(side="left", fill="x", expand=True)
        self.stop_button = ttk.Button(footer, text="Stop Game", command=self.stop_game, state="disabled")
        self.stop_button.pack(side="right", padx=(8, 0))
        self.start_button = ttk.Button(footer, text="Start Game", command=self.start_game)
        self.start_button.pack(side="right")
        ttk.Button(footer, text="Check", command=self._validate_and_report).pack(side="right", padx=(8, 0))
        ttk.Button(footer, text="Save Config", command=self._save_config_as).pack(side="right", padx=(8, 0))
        ttk.Button(footer, text="Load Config", command=self._load_config_file).pack(side="right", padx=(8, 0))

    def _build_game_page(self, parent: ttk.Notebook) -> ttk.Frame:
        page = ttk.Frame(parent, padding=10)
        settings = ttk.LabelFrame(page, text="Players", padding=10)
        settings.pack(fill="x")

        ttk.Label(settings, text="Mode").grid(row=0, column=0, sticky="w", padx=(0, 10), pady=5)
        ttk.Combobox(settings, textvariable=self.mode_var, values=list(MODE_CHOICES), state="readonly").grid(
            row=0,
            column=1,
            sticky="ew",
            columnspan=3,
            pady=5,
        )

        ttk.Label(settings, text="Wolf source").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=5)
        ttk.Combobox(settings, textvariable=self.wolf_source_var, values=SOURCE_CHOICES, state="readonly", width=14).grid(
            row=1,
            column=1,
            sticky="w",
            pady=5,
        )
        ttk.Label(settings, text="Sheep source").grid(row=1, column=2, sticky="e", padx=(12, 10), pady=5)
        ttk.Combobox(settings, textvariable=self.sheep_source_var, values=SOURCE_CHOICES, state="readonly", width=14).grid(
            row=1,
            column=3,
            sticky="w",
            pady=5,
        )

        self._add_path_row(settings, 2, "Wolf checkpoint", "wolf_checkpoint", self._use_latest_wolf)
        self._add_path_row(settings, 3, "Sheep checkpoint", "sheep_checkpoint", self._use_latest_sheep)
        settings.columnconfigure(1, weight=1)

        runtime = ttk.LabelFrame(page, text="Runtime", padding=10)
        runtime.pack(fill="x", pady=(10, 0))
        self._add_editor(runtime, 0, 0, PARAMS_BY_KEY["seed"])
        ttk.Label(runtime, text="FPS").grid(row=0, column=2, sticky="e", padx=(12, 10), pady=5)
        ttk.Entry(runtime, textvariable=self.fps_var, width=12).grid(row=0, column=3, sticky="w", pady=5)
        ttk.Label(runtime, text="Reset delay frames").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=5)
        ttk.Entry(runtime, textvariable=self.reset_delay_var, width=12).grid(row=1, column=1, sticky="w", pady=5)
        ttk.Checkbutton(runtime, text="Show sensor rays", variable=self.show_rays_var, command=self._refresh_command).grid(
            row=1,
            column=2,
            sticky="w",
            pady=5,
        )
        ttk.Checkbutton(runtime, text="Show movement trails", variable=self.show_trails_var, command=self._refresh_command).grid(
            row=1,
            column=3,
            sticky="w",
            pady=5,
        )

        map_frame = ttk.LabelFrame(page, text="Manual Map", padding=10)
        map_frame.pack(fill="x", pady=(10, 0))
        ttk.Label(map_frame, text="Map JSON").grid(row=0, column=0, sticky="w", padx=(0, 10), pady=5)
        ttk.Entry(map_frame, textvariable=self.map_file_var).grid(row=0, column=1, sticky="ew", pady=5)
        ttk.Button(map_frame, text="Browse", command=self._browse_map).grid(row=0, column=2, padx=6)
        ttk.Button(map_frame, text="Clear", command=self._clear_map).grid(row=0, column=3)
        map_frame.columnconfigure(1, weight=1)

        config_frame = ttk.LabelFrame(page, text="Config Source", padding=10)
        config_frame.pack(fill="x", pady=(10, 0))
        ttk.Button(config_frame, text="Load run/gui config", command=self._load_config_file).pack(side="left")
        ttk.Button(config_frame, text="Load from wolf checkpoint", command=lambda: self._load_checkpoint_config("wolf_checkpoint")).pack(
            side="left",
            padx=(8, 0),
        )
        ttk.Button(config_frame, text="Load from sheep checkpoint", command=lambda: self._load_checkpoint_config("sheep_checkpoint")).pack(
            side="left",
            padx=(8, 0),
        )
        ttk.Button(config_frame, text="Use latest checkpoints", command=self._use_latest_checkpoints).pack(side="left", padx=(8, 0))
        return page

    def _build_group_page(self, parent: ttk.Notebook, group: str) -> ttk.Frame:
        page = ttk.Frame(parent, padding=10)
        canvas = tk.Canvas(page, highlightthickness=0)
        scrollbar = ttk.Scrollbar(page, orient="vertical", command=canvas.yview)
        content = ttk.Frame(canvas)
        content.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=content, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        for row, spec in enumerate(specs_for_group(group)):
            if spec.read_only:
                continue
            self._add_editor(content, row, 0, spec)
        content.columnconfigure(1, weight=1)
        return page

    def _build_rule_page(self, parent: ttk.Notebook) -> ttk.Frame:
        page = ttk.Frame(parent, padding=10)
        for row, key in enumerate(RULE_KEYS):
            self._add_editor(page, row, 0, PARAMS_BY_KEY[key])
        page.columnconfigure(1, weight=1)
        return page

    def _add_path_row(self, parent: ttk.Frame, row: int, label: str, key: str, latest_command) -> None:
        spec = PARAMS_BY_KEY[key]
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=5)
        var = self.string_vars.setdefault(key, tk.StringVar(value=str(self.values.get(key, ""))))
        var.trace_add("write", lambda *_args, k=key, v=var: self._set_value(k, v.get()))
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", pady=5)
        ttk.Button(parent, text="Browse", command=lambda k=key: self._browse_checkpoint(k)).grid(row=row, column=2, padx=6)
        ttk.Button(parent, text="Latest", command=latest_command).grid(row=row, column=3)
        self.widgets[key] = parent
        _ = spec

    def _add_editor(self, parent: ttk.Frame, row: int, col: int, spec: ParamSpec) -> None:
        label = ttk.Label(parent, text=spec.label_zh)
        label.grid(row=row, column=col, sticky="w", padx=(0, 10), pady=4)
        tooltip = spec.help_zh if not spec.risk_zh else f"{spec.help_zh}\nRisk: {spec.risk_zh}"
        label.configure(cursor="question_arrow")

        if spec.value_type is bool:
            var = self.bool_vars.setdefault(spec.key, tk.BooleanVar(value=bool(self.values.get(spec.key, spec.default))))
            widget = ttk.Checkbutton(parent, variable=var, command=lambda k=spec.key, v=var: self._set_value(k, v.get()))
            widget.grid(row=row, column=col + 1, sticky="w", pady=4)
        elif spec.choices:
            var = self.string_vars.setdefault(spec.key, tk.StringVar(value=str(self.values.get(spec.key, spec.default))))
            widget = ttk.Combobox(parent, textvariable=var, values=[str(choice) for choice in spec.choices], state="readonly")
            widget.bind("<<ComboboxSelected>>", lambda _event, k=spec.key, v=var: self._set_value(k, v.get()))
            widget.grid(row=row, column=col + 1, sticky="ew", pady=4)
        else:
            var = self.string_vars.setdefault(spec.key, tk.StringVar(value=str(self.values.get(spec.key, spec.default))))
            var.trace_add("write", lambda *_args, k=spec.key, v=var: self._set_value(k, v.get()))
            widget = ttk.Entry(parent, textvariable=var)
            widget.grid(row=row, column=col + 1, sticky="ew", pady=4)
        widget.configure(cursor="")
        widget.tooltip_text = tooltip  # type: ignore[attr-defined]
        self.widgets[spec.key] = widget

    def _set_value(self, key: str, value: object) -> None:
        spec = PARAMS_BY_KEY[key]
        if spec.value_type is bool:
            self.values[key] = bool(value)
        else:
            self.values[key] = value
        self._refresh_command()

    def _game_options(self) -> dict[str, object]:
        return {
            "mode": MODE_CHOICES[self.mode_var.get()],
            "wolf_source": self.wolf_source_var.get(),
            "sheep_source": self.sheep_source_var.get(),
            "fps": self.fps_var.get().strip(),
            "reset_delay_frames": self.reset_delay_var.get().strip(),
            "show_rays": self.show_rays_var.get(),
            "show_trails": self.show_trails_var.get(),
            "map_json": self.map_file_var.get().strip(),
        }

    def _command(self) -> list[str]:
        return build_game_command(self.values, self._game_options(), project_root=self.project_root)

    def _refresh_command(self) -> None:
        if not hasattr(self, "command_text"):
            return
        try:
            text = command_to_string(self._command())
        except Exception as exc:  # noqa: BLE001 - command preview should not crash the UI.
            text = f"Configuration is not valid yet: {exc}"
        self.command_text.configure(state="normal")
        self.command_text.delete("1.0", "end")
        self.command_text.insert("1.0", text)
        self.command_text.configure(state="disabled")

    def _sync_widgets_from_values(self) -> None:
        for key, var in self.string_vars.items():
            var.set(str(self.values.get(key, PARAMS_BY_KEY[key].default)))
        for key, var in self.bool_vars.items():
            var.set(bool(self.values.get(key, PARAMS_BY_KEY[key].default)))
        self._refresh_command()

    def _validate_basic(self) -> bool:
        try:
            fps = int(self.fps_var.get())
            reset_delay = int(self.reset_delay_var.get())
        except ValueError:
            messagebox.showerror("Invalid settings", "FPS and reset delay must be integers.")
            return False
        if fps < 5 or fps > 240:
            messagebox.showerror("Invalid settings", "FPS must be between 5 and 240.")
            return False
        if reset_delay < 0:
            messagebox.showerror("Invalid settings", "Reset delay must be >= 0.")
            return False
        map_file = self.map_file_var.get().strip()
        if map_file and not Path(map_file).expanduser().exists():
            messagebox.showerror("Invalid map", f"Map JSON does not exist:\n{map_file}")
            return False

        errors, warnings = validate_values(self.values, base_path=self.project_root)
        relevant_errors = [
            item
            for item in errors
            if not (
                item.startswith("updates ")
                or item.startswith("rollout_steps ")
                or item.startswith("num_envs ")
                or item.startswith("env_workers ")
                or item.startswith("save_interval ")
                or item.startswith("log_interval ")
                or item.startswith("minibatch_size ")
                or item.startswith("wolf checkpoint does not exist")
                or item.startswith("sheep checkpoint does not exist")
                or "opponent_checkpoint" in item
                or "opponent_source" in item
            )
        ]
        if relevant_errors:
            messagebox.showerror("Invalid config", "\n".join(relevant_errors))
            return False
        if warnings:
            self.status_var.set("Warnings: " + " | ".join(warnings[:2]))
        return True

    def _validate_checkpoints(self) -> bool:
        blocking: list[str] = []
        warnings: list[str] = []
        gui_config = config_from_values(self.values)
        config_hash = training_config_hash(
            gui_config.env_cfg,
            gui_config.obs_cfg,
            gui_config.reward_cfg,
            gui_config.model_cfg,
            gui_config.ppo_cfg,
        )
        expected_shape = (gui_config.obs_cfg.token_count, gui_config.obs_cfg.token_feature_dim)
        for label, value, role in (
            ("Wolf checkpoint", gui_config.wolf_checkpoint, "wolf"),
            ("Sheep checkpoint", gui_config.sheep_checkpoint, "sheep"),
        ):
            if not value:
                continue
            path = Path(value)
            if not path.is_absolute():
                path = self.project_root / path
            report = inspect_checkpoint(
                path,
                expected_role=role,
                expected_obs_shape=expected_shape,
                expected_config_hash=config_hash,
            )
            blocking.extend(f"{label}: {item}" for item in report.errors)
            warnings.extend(f"{label}: {item}" for item in report.warnings)
        if blocking:
            messagebox.showerror("Checkpoint mismatch", "\n".join(blocking))
            return False
        if warnings:
            self.status_var.set("Checkpoint warnings: " + " | ".join(warnings[:2]))
        return True

    def _validate_and_report(self) -> bool:
        if not self._validate_basic():
            return False
        if not self._validate_checkpoints():
            return False
        messagebox.showinfo("Config valid", "Game configuration is valid.")
        return True

    def _browse_checkpoint(self, key: str) -> None:
        path = filedialog.askopenfilename(
            title="Select PPO checkpoint",
            initialdir=str(self.project_root),
            filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")],
        )
        if path:
            self.values[key] = path
            self._sync_widgets_from_values()

    def _browse_map(self) -> None:
        path = filedialog.askopenfilename(
            title="Select map JSON",
            initialdir=str(self.project_root / "maps" if (self.project_root / "maps").exists() else self.project_root),
            filetypes=[("Map JSON", "*.json"), ("All files", "*.*")],
        )
        if path:
            self.map_file_var.set(path)
            self._refresh_command()

    def _clear_map(self) -> None:
        self.map_file_var.set("")
        self._refresh_command()

    def _load_config_file(self) -> None:
        selected = filedialog.askopenfilename(
            title="Load game/training config",
            initialdir=str(self.project_root / "runs" if (self.project_root / "runs").exists() else self.project_root),
            filetypes=[("JSON config", "*.json"), ("All files", "*.*")],
        )
        if not selected:
            return
        try:
            gui_config = load_gui_config(selected)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Load failed", str(exc))
            return
        self.values = values_from_config(gui_config)
        self.loaded_config_path.set(f"Loaded config: {selected}")
        self._sync_widgets_from_values()

    def _load_checkpoint_config(self, key: str) -> None:
        checkpoint = str(self.values.get(key, "")).strip()
        if not checkpoint:
            messagebox.showinfo("No checkpoint", "Select a checkpoint first.")
            return
        sidecar = Path(checkpoint).with_suffix(".json")
        if not sidecar.exists():
            messagebox.showinfo("No metadata", f"No sidecar config found:\n{sidecar}")
            return
        try:
            gui_config = load_gui_config(sidecar)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Load failed", str(exc))
            return
        old_wolf = self.values.get("wolf_checkpoint", "")
        old_sheep = self.values.get("sheep_checkpoint", "")
        self.values = values_from_config(gui_config)
        self.values["wolf_checkpoint"] = old_wolf
        self.values["sheep_checkpoint"] = old_sheep
        self.loaded_config_path.set(f"Loaded checkpoint config: {sidecar}")
        self._sync_widgets_from_values()

    def _save_config_as(self) -> None:
        selected = filedialog.asksaveasfilename(
            title="Save game config",
            initialdir=str(self.project_root),
            initialfile="game_config.json",
            defaultextension=".json",
            filetypes=[("JSON config", "*.json"), ("All files", "*.*")],
        )
        if not selected:
            return
        try:
            save_gui_config(selected, config_from_values(self.values))
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        self.status_var.set(f"Saved config: {selected}")

    def _latest_checkpoint(self, role: str) -> Path | None:
        candidates: list[Path] = []
        for folder in (self.project_root / "checkpoints" / role, self.project_root / "runs"):
            if folder.exists():
                candidates.extend(folder.rglob(f"{role}_ppo_update_*.pt"))
        if not candidates:
            return None
        return max(candidates, key=lambda path: path.stat().st_mtime)

    def _use_latest_wolf(self) -> None:
        self._use_latest("wolf")

    def _use_latest_sheep(self) -> None:
        self._use_latest("sheep")

    def _use_latest_checkpoints(self) -> None:
        self._use_latest("wolf", quiet=True)
        self._use_latest("sheep", quiet=True)
        self.status_var.set("Selected latest checkpoints")

    def _use_latest(self, role: str, quiet: bool = False) -> None:
        latest = self._latest_checkpoint(role)
        if latest is None:
            if not quiet:
                messagebox.showinfo("No checkpoint", f"No {role} checkpoint found.")
            return
        self.values[f"{role}_checkpoint"] = str(latest)
        self._sync_widgets_from_values()
        if not quiet:
            self.status_var.set(f"Selected latest {role}: {latest.name}")

    def start_game(self) -> None:
        if self.process is not None and self.process.poll() is None:
            messagebox.showinfo("Game is running", "Close or stop the current game before starting another one.")
            return
        if not self._validate_basic() or not self._validate_checkpoints():
            return

        command = self._command()
        try:
            self.process = subprocess.Popen(command, cwd=self.project_root)
        except OSError as exc:
            messagebox.showerror("Launch failed", str(exc))
            return

        self.status_var.set(f"Game running: {MODE_CHOICES[self.mode_var.get()]}")
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")

    def stop_game(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.status_var.set("Stopping game...")

    def _poll_process(self) -> None:
        if self.process is not None and self.process.poll() is not None:
            code = self.process.returncode
            self.process = None
            self.start_button.config(state="normal")
            self.stop_button.config(state="disabled")
            self.status_var.set(f"Game exited with code {code}")
        self.root.after(500, self._poll_process)

    def on_close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            if not messagebox.askyesno("Quit", "A game is still running. Stop it and close the launcher?"):
                return
            self.process.terminate()
        self.root.destroy()


def main(argv: Iterable[str] | None = None) -> None:
    _ = argv
    root = tk.Tk()
    GameLauncherGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
