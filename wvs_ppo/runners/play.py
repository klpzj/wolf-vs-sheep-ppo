from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from wvs_ppo.config import EnvConfig, ModelConfig, ObsConfig, PPOConfig, RenderConfig, RewardConfig, TrainConfig
from wvs_ppo.env import WolfVsSheepPPOEnv
from wvs_ppo.env.maps import load_manual_map
from wvs_ppo.render import PygameViewer
from wvs_ppo.rl import PPOAgent
from wvs_ppo.runners.train import effective_config_dict, load_config_json, write_effective_config
from wvs_ppo.selfplay import random_action_batch, rule_action_batch


def random_action(rng: np.random.Generator) -> np.ndarray:
    return random_action_batch(1, rng)[0]


def zero_action() -> np.ndarray:
    return np.zeros(2, dtype=np.float32)


def format_action(action: object) -> str:
    vec = np.asarray(action, dtype=np.float32).reshape(-1)
    if vec.size < 2:
        return "[+0.00,+0.00]"
    return f"[{vec[0]:+.2f},{vec[1]:+.2f}]"


def _actor_label(is_player: bool, checkpoint_path: str | None, source: str) -> str:
    if is_player:
        return "human"
    if source == "rule":
        return "rule"
    if source == "random":
        return "random"
    if checkpoint_path:
        return f"AI: {Path(checkpoint_path).name}"
    return "random AI"


def _float_csv(value: str, expected_count: int, label: str) -> list[float]:
    parts = [part.strip() for part in value.replace(";", ",").split(",") if part.strip()]
    if len(parts) != expected_count:
        raise argparse.ArgumentTypeError(f"{label} must have {expected_count} comma-separated numbers")
    try:
        return [float(part) for part in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{label} values must be numbers") from exc


def _point_arg(value: str) -> list[float]:
    return _float_csv(value, 2, "spawn point")


def _obstacle_arg(value: str) -> dict[str, float]:
    x, y, radius = _float_csv(value, 3, "manual obstacle")
    if radius <= 0.0:
        raise argparse.ArgumentTypeError("manual obstacle radius must be > 0")
    return {"x": x, "y": y, "radius": radius}


def _validate_env_config(env_cfg: EnvConfig) -> None:
    if int(env_cfg.width) <= 0 or int(env_cfg.height) <= 0:
        raise ValueError("map width and height must be > 0")
    if int(env_cfg.max_episode_steps) <= 0:
        raise ValueError("max_episode_steps must be > 0")
    if int(env_cfg.obstacle_count) < 0:
        raise ValueError("obstacle_count must be >= 0")
    if float(env_cfg.obstacle_radius_min) < 0.0 or float(env_cfg.obstacle_radius_max) < 0.0:
        raise ValueError("obstacle radii must be >= 0")
    if float(env_cfg.obstacle_radius_min) > float(env_cfg.obstacle_radius_max):
        raise ValueError("obstacle_radius_min must be <= obstacle_radius_max")
    if not 0.0 <= float(env_cfg.collision_bounce) <= 1.0:
        raise ValueError("collision_bounce must be between 0 and 1")


def _validate_reward_config(reward_cfg: RewardConfig) -> None:
    if float(reward_cfg.wolf_near_distance_range) < 0.0:
        raise ValueError("wolf_near_distance_range must be >= 0")
    if float(reward_cfg.sheep_near_danger_range) < 0.0:
        raise ValueError("sheep_near_danger_range must be >= 0")
    if float(reward_cfg.wall_stick_penalty_range) < 0.0:
        raise ValueError("wall_stick_penalty_range must be >= 0")
    if float(reward_cfg.wall_stick_penalty_power) < 1.0:
        raise ValueError("wall_stick_penalty_power must be >= 1")


def _set_if_present(args: argparse.Namespace, arg_name: str, target: object, field_name: str) -> None:
    if hasattr(args, arg_name):
        value = getattr(args, arg_name)
        if value is not None:
            setattr(target, field_name, value)


ENV_ARG_MAP = {
    "env_width": "width",
    "env_height": "height",
    "max_episode_steps": "max_episode_steps",
    "obstacles": "obstacle_count",
    "wolf_max_accel": "wolf_max_accel",
    "sheep_max_accel": "sheep_max_accel",
    "wolf_max_speed": "wolf_max_speed",
    "sheep_max_speed": "sheep_max_speed",
    "wolf_radius": "wolf_radius",
    "sheep_radius": "sheep_radius",
    "natural_speed_decay": "natural_speed_decay",
    "collision_bounce": "collision_bounce",
    "obstacle_radius_min": "obstacle_radius_min",
    "obstacle_radius_max": "obstacle_radius_max",
    "min_spawn_distance": "min_spawn_distance",
    "spawn_margin": "spawn_margin",
}
OBS_ARG_MAP = {
    "ray_count": "ray_count",
    "fov_sector_count": "fov_sector_count",
    "fov_samples_per_sector": "fov_samples_per_sector",
    "sensor_range": "sensor_range",
    "near_range": "near_range",
    "reference_episode_steps": "reference_episode_steps",
    "global_max_agent_speed": "global_max_agent_speed",
    "global_max_relative_speed": "global_max_relative_speed",
}
REWARD_ARG_MAP = {
    "catch_reward": "catch_reward",
    "sheep_die_penalty": "sheep_die_penalty",
    "escape_reward": "escape_reward",
    "wolf_timeout_penalty": "wolf_timeout_penalty",
    "wolf_alive_penalty": "wolf_alive_penalty",
    "sheep_alive_reward": "sheep_alive_reward",
    "wolf_crash_penalty": "wolf_crash_penalty",
    "sheep_crash_penalty": "sheep_crash_penalty",
    "wolf_distance_coef": "wolf_distance_coef",
    "wolf_near_distance_coef": "wolf_near_distance_coef",
    "wolf_near_distance_range": "wolf_near_distance_range",
    "wolf_near_distance_power": "wolf_near_distance_power",
    "sheep_distance_coef": "sheep_distance_coef",
    "sheep_near_danger_coef": "sheep_near_danger_coef",
    "sheep_near_danger_range": "sheep_near_danger_range",
    "sheep_near_danger_power": "sheep_near_danger_power",
    "sheep_clearance_coef": "sheep_clearance_coef",
    "wolf_wall_stick_penalty": "wolf_wall_stick_penalty",
    "sheep_wall_stick_penalty": "sheep_wall_stick_penalty",
    "wall_stick_penalty_range": "wall_stick_penalty_range",
    "wall_stick_penalty_power": "wall_stick_penalty_power",
}


def build_env_config_from_args(args: argparse.Namespace, base: EnvConfig | None = None) -> EnvConfig:
    env_cfg = EnvConfig(**{**(base or EnvConfig()).__dict__})
    if getattr(args, "seed", None) is not None:
        env_cfg.seed = int(args.seed)
    if getattr(args, "map_json", None):
        env_cfg = load_manual_map(args.map_json, env_cfg)

    updates = {**env_cfg.__dict__}
    for arg_name, field_name in ENV_ARG_MAP.items():
        value = getattr(args, arg_name, None)
        if value is not None:
            updates[field_name] = value

    if getattr(args, "obstacles", None) is not None:
        updates["obstacle_count"] = int(args.obstacles)
        updates["manual_obstacles"] = None
    if getattr(args, "wolf_spawn", None) is not None:
        updates["wolf_spawn"] = list(args.wolf_spawn)
    if getattr(args, "sheep_spawn", None) is not None:
        updates["sheep_spawn"] = list(args.sheep_spawn)
    if getattr(args, "manual_obstacles", None) is not None:
        updates["manual_obstacles"] = list(args.manual_obstacles)
        updates["obstacle_count"] = len(args.manual_obstacles)

    env_cfg = EnvConfig(**updates)
    _validate_env_config(env_cfg)
    return env_cfg


def build_obs_config_from_args(args: argparse.Namespace, base: ObsConfig | None = None) -> ObsConfig:
    obs_cfg = ObsConfig(**{**(base or ObsConfig()).__dict__})
    for arg_name, field_name in OBS_ARG_MAP.items():
        _set_if_present(args, arg_name, obs_cfg, field_name)
    obs_cfg.__post_init__()
    return obs_cfg


def build_reward_config_from_args(args: argparse.Namespace, base: RewardConfig | None = None) -> RewardConfig:
    reward_cfg = RewardConfig(**{**(base or RewardConfig()).__dict__})
    updates = reward_cfg.__dict__.copy()
    for arg_name, field_name in REWARD_ARG_MAP.items():
        value = getattr(args, arg_name, None)
        if value is not None:
            updates[field_name] = value

    reward_cfg = RewardConfig(**updates)
    _validate_reward_config(reward_cfg)
    return reward_cfg


def build_play_configs_from_args(
    args: argparse.Namespace,
) -> tuple[EnvConfig, ObsConfig, RewardConfig, ModelConfig, PPOConfig, TrainConfig, str | None, str | None]:
    if getattr(args, "config_json", None):
        env_cfg, obs_cfg, reward_cfg, model_cfg, ppo_cfg, train_cfg, wolf_checkpoint, sheep_checkpoint = load_config_json(
            args.config_json
        )
    else:
        env_cfg = EnvConfig()
        obs_cfg = ObsConfig()
        reward_cfg = RewardConfig()
        model_cfg = ModelConfig()
        ppo_cfg = PPOConfig()
        train_cfg = TrainConfig()
        wolf_checkpoint = None
        sheep_checkpoint = None

    env_cfg = build_env_config_from_args(args, env_cfg)
    obs_cfg = build_obs_config_from_args(args, obs_cfg)
    reward_cfg = build_reward_config_from_args(args, reward_cfg)
    if getattr(args, "seed", None) is not None:
        train_cfg.seed = int(args.seed)
    else:
        env_cfg.seed = int(train_cfg.seed)
    for arg_name, field_name in (
        ("device", "device"),
        ("rule_noise", "rule_noise"),
        ("rule_avoidance_weight", "rule_avoidance_weight"),
        ("rule_chase_weight", "rule_chase_weight"),
    ):
        _set_if_present(args, arg_name, train_cfg, field_name)
    if getattr(args, "wolf", None) is not None:
        wolf_checkpoint = args.wolf
    if getattr(args, "sheep", None) is not None:
        sheep_checkpoint = args.sheep
    return env_cfg, obs_cfg, reward_cfg, model_cfg, ppo_cfg, train_cfg, wolf_checkpoint, sheep_checkpoint


def _print_effective_config(data: Mapping[str, Any]) -> None:
    print(json.dumps(data, indent=2, sort_keys=True, default=str), flush=True)


def play(
    mode: str,
    wolf_path: str | None,
    sheep_path: str | None,
    seed: int,
    fps: int,
    show_rays: bool = True,
    show_trails: bool = True,
    reset_delay_frames: int = 45,
    wolf_source: str = "checkpoint",
    sheep_source: str = "checkpoint",
    env_config: EnvConfig | None = None,
    obs_config: ObsConfig | None = None,
    reward_config: RewardConfig | None = None,
    device: str = "auto",
    rule_noise: float = 0.05,
    rule_avoidance_weight: float = 1.0,
    rule_chase_weight: float = 1.0,
) -> None:
    env_cfg = EnvConfig(**{**(env_config or EnvConfig()).__dict__, "seed": int(seed)})
    obs_cfg = ObsConfig(**(obs_config or ObsConfig()).__dict__)
    reward_cfg = RewardConfig(**(reward_config or RewardConfig()).__dict__)
    env = WolfVsSheepPPOEnv(env_cfg, reward_cfg, obs_cfg, seed=seed)
    obs = env.reset(seed=seed)
    viewer = PygameViewer(env_cfg, RenderConfig(fps=fps, show_rays=show_rays, show_trails=show_trails))
    wolf_is_player = mode in {"human-wolf", "human-vs-human"}
    sheep_is_player = mode in {"human-sheep", "human-vs-human"}
    if wolf_is_player:
        wolf_source = "human"
    if sheep_is_player:
        sheep_source = "human"
    wolf_agent = PPOAgent.from_checkpoint(wolf_path, device=device, load_optimizer=False) if wolf_path and wolf_source == "checkpoint" else None
    sheep_agent = PPOAgent.from_checkpoint(sheep_path, device=device, load_optimizer=False) if sheep_path and sheep_source == "checkpoint" else None
    expected_obs_shape = tuple(env.observation_shape)
    for role, agent in (("wolf", wolf_agent), ("sheep", sheep_agent)):
        if agent is not None and tuple(agent.obs_shape) != expected_obs_shape:
            raise ValueError(f"{role} checkpoint obs_shape {tuple(agent.obs_shape)} does not match game obs_shape {expected_obs_shape}")
    rng = np.random.default_rng(seed)
    total_wolf = 0.0
    total_sheep = 0.0
    episode = 1
    paused = False
    done_cooldown = 0
    last_result = "ready"
    last_info = {"step_count": 0, "distance": env.world.distance()}
    wolf_action = zero_action()
    sheep_action = zero_action()
    wolf_actor = _actor_label(wolf_source == "human", wolf_path, wolf_source)
    sheep_actor = _actor_label(sheep_source == "human", sheep_path, sheep_source)

    def reset_episode(result: str = "reset") -> None:
        nonlocal obs, total_wolf, total_sheep, last_result, last_info, wolf_action, sheep_action, done_cooldown
        obs = env.reset()
        viewer.reset_trails()
        total_wolf = 0.0
        total_sheep = 0.0
        last_result = result
        last_info = {"step_count": 0, "distance": env.world.distance()}
        wolf_action = zero_action()
        sheep_action = zero_action()
        done_cooldown = 0

    try:
        while not viewer.closed:
            commands = viewer.poll_events()
            if "quit" in commands:
                break
            if "fps_up" in commands:
                viewer.set_fps(int(viewer.render_config.fps) + 10)
            if "fps_down" in commands:
                viewer.set_fps(int(viewer.render_config.fps) - 10)
            if "toggle_pause" in commands:
                paused = not paused
            if "reset" in commands:
                reset_episode("manual reset")
                paused = False

            status = "paused" if paused else "running"
            if done_cooldown > 0:
                done_cooldown -= 1
                seconds = math.ceil(done_cooldown / max(1, int(viewer.render_config.fps)))
                status = f"{last_result}; next episode in {seconds}s"
                if done_cooldown <= 0:
                    episode += 1
                    reset_episode("ready")
                    status = "running"
            elif not paused:
                if wolf_source == "human":
                    wolf_action = viewer.action_from_keyboard("wolf")
                elif wolf_source == "checkpoint" and wolf_agent is not None:
                    wolf_action, _, _ = wolf_agent.act(obs["wolf"], deterministic=True)
                elif wolf_source == "rule":
                    wolf_action = rule_action_batch(
                        obs["wolf"][None, ...],
                        "wolf",
                        rng,
                        noise=rule_noise,
                        avoidance_weight=rule_avoidance_weight,
                        chase_weight=rule_chase_weight,
                    )[0]
                else:
                    wolf_action = random_action(rng)

                if sheep_source == "human":
                    sheep_action = viewer.action_from_keyboard("sheep")
                elif sheep_source == "checkpoint" and sheep_agent is not None:
                    sheep_action, _, _ = sheep_agent.act(obs["sheep"], deterministic=True)
                elif sheep_source == "rule":
                    sheep_action = rule_action_batch(
                        obs["sheep"][None, ...],
                        "sheep",
                        rng,
                        noise=rule_noise,
                        avoidance_weight=rule_avoidance_weight,
                        chase_weight=rule_chase_weight,
                    )[0]
                else:
                    sheep_action = random_action(rng)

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
                    "wolf_action": format_action(wolf_action),
                    "sheep_action": format_action(sheep_action),
                },
            )
    finally:
        viewer.close()


def _default(defaults: bool, value: object) -> object | None:
    return value if defaults else None


def build_arg_parser(defaults: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Play/watch Wolf vs Sheep PPO")
    parser.add_argument("--config-json", default=None, help="Load full Env/Obs/Reward/Checkpoint settings from JSON.")
    parser.add_argument("--dry-run-config", action="store_true", default=False, help="Validate and print effective game config only.")
    parser.add_argument("--dump-effective-config", default=None, help="Write effective game config JSON and continue unless --dry-run-config is set.")
    parser.add_argument(
        "--mode",
        choices=["ai-vs-ai", "human-wolf", "human-sheep", "human-vs-human"],
        default=_default(defaults, "human-wolf"),
    )
    parser.add_argument("--wolf", default=None, help="Wolf checkpoint. Omit for random wolf.")
    parser.add_argument("--sheep", default=None, help="Sheep checkpoint. Omit for random sheep.")
    parser.add_argument("--wolf-source", choices=["human", "checkpoint", "rule", "random"], default=_default(defaults, "checkpoint"))
    parser.add_argument("--sheep-source", choices=["human", "checkpoint", "rule", "random"], default=_default(defaults, "checkpoint"))
    parser.add_argument("--seed", type=int, default=_default(defaults, 42))
    parser.add_argument("--device", default=_default(defaults, TrainConfig.device), help="Inference device: auto/cpu/cuda.")
    parser.add_argument("--fps", type=int, default=_default(defaults, 60))
    parser.add_argument("--show-rays", action=argparse.BooleanOptionalAction, default=_default(defaults, True))
    parser.add_argument("--show-trails", action=argparse.BooleanOptionalAction, default=_default(defaults, True))
    parser.add_argument("--reset-delay-frames", type=int, default=_default(defaults, 45))
    parser.add_argument("--map-json", default=None, help="Manual map JSON file with width/height/spawns/obstacles.")
    parser.add_argument("--env-width", type=int, default=None, help="Arena width.")
    parser.add_argument("--env-height", type=int, default=None, help="Arena height.")
    parser.add_argument("--max-episode-steps", type=int, default=None, help="Maximum steps before timeout.")
    parser.add_argument("--obstacles", "--obstacle-count", type=int, default=None, help="Random obstacle count.")
    parser.add_argument("--wolf-max-accel", type=float, default=None)
    parser.add_argument("--sheep-max-accel", type=float, default=None)
    parser.add_argument("--wolf-max-speed", type=float, default=None)
    parser.add_argument("--sheep-max-speed", type=float, default=None)
    parser.add_argument("--wolf-radius", type=float, default=None)
    parser.add_argument("--sheep-radius", type=float, default=None)
    parser.add_argument("--natural-speed-decay", type=float, default=None)
    parser.add_argument("--collision-bounce", type=float, default=None)
    parser.add_argument("--obstacle-radius-min", type=float, default=None, help="Random obstacle minimum radius.")
    parser.add_argument("--obstacle-radius-max", type=float, default=None, help="Random obstacle maximum radius.")
    parser.add_argument("--min-spawn-distance", type=float, default=None, help="Random spawn minimum wolf/sheep distance.")
    parser.add_argument("--spawn-margin", type=float, default=None, help="Random spawn margin from arena edges.")
    parser.add_argument("--ray-count", type=int, default=None)
    parser.add_argument("--fov-sector-count", type=int, default=None)
    parser.add_argument("--fov-samples-per-sector", type=int, default=None)
    parser.add_argument("--sensor-range", type=float, default=None)
    parser.add_argument("--near-range", type=float, default=None)
    parser.add_argument("--reference-episode-steps", type=float, default=None)
    parser.add_argument("--global-max-agent-speed", type=float, default=None)
    parser.add_argument("--global-max-relative-speed", type=float, default=None)
    parser.add_argument("--catch-reward", type=float, default=None)
    parser.add_argument("--sheep-die-penalty", type=float, default=None)
    parser.add_argument("--escape-reward", type=float, default=None)
    parser.add_argument("--wolf-timeout-penalty", type=float, default=None)
    parser.add_argument("--wolf-alive-penalty", type=float, default=None)
    parser.add_argument("--sheep-alive-reward", type=float, default=None)
    parser.add_argument("--wolf-crash-penalty", type=float, default=None)
    parser.add_argument("--sheep-crash-penalty", type=float, default=None)
    parser.add_argument("--wolf-distance-coef", type=float, default=None)
    parser.add_argument("--wolf-near-distance-coef", type=float, default=None)
    parser.add_argument("--wolf-near-distance-range", type=float, default=None)
    parser.add_argument("--wolf-near-distance-power", type=float, default=None)
    parser.add_argument("--sheep-distance-coef", type=float, default=None)
    parser.add_argument("--sheep-near-danger-coef", type=float, default=None)
    parser.add_argument("--sheep-near-danger-range", type=float, default=None)
    parser.add_argument("--sheep-near-danger-power", type=float, default=None)
    parser.add_argument("--sheep-clearance-coef", type=float, default=None)
    parser.add_argument("--wolf-wall-stick-penalty", type=float, default=None)
    parser.add_argument("--sheep-wall-stick-penalty", type=float, default=None)
    parser.add_argument("--wall-stick-penalty-range", type=float, default=None)
    parser.add_argument("--wall-stick-penalty-power", type=float, default=None)
    parser.add_argument("--rule-noise", type=float, default=None)
    parser.add_argument("--rule-avoidance-weight", type=float, default=None)
    parser.add_argument("--rule-chase-weight", type=float, default=None)
    parser.add_argument("--wolf-spawn", type=_point_arg, default=None, help="Fixed wolf spawn as x,y.")
    parser.add_argument("--sheep-spawn", type=_point_arg, default=None, help="Fixed sheep spawn as x,y.")
    parser.add_argument(
        "--manual-obstacle",
        dest="manual_obstacles",
        action="append",
        type=_obstacle_arg,
        default=None,
        help="Fixed circular obstacle as x,y,radius. Can be repeated.",
    )
    return parser


def _argv_has_config_json(argv: list[str]) -> bool:
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--config-json", default=None)
    known, _unknown = probe.parse_known_args(argv)
    return bool(known.config_json)


def main(argv: Iterable[str] | None = None) -> None:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    parser = build_arg_parser(defaults=not _argv_has_config_json(raw_argv))
    args = parser.parse_args(raw_argv)
    try:
        env_config, obs_config, reward_config, model_config, ppo_config, train_config, wolf_path, sheep_path = build_play_configs_from_args(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(f"invalid settings: {exc}")

    data = effective_config_dict(
        env_config,
        obs_config,
        reward_config,
        model_config,
        ppo_config,
        train_config,
        wolf_path,
        sheep_path,
    )
    if args.dump_effective_config:
        write_effective_config(args.dump_effective_config, data)
    if args.dry_run_config:
        _print_effective_config(data)
        return

    mode = args.mode or "human-wolf"
    fps = int(args.fps if args.fps is not None else 60)
    show_rays = True if args.show_rays is None else bool(args.show_rays)
    show_trails = True if args.show_trails is None else bool(args.show_trails)
    reset_delay_frames = int(args.reset_delay_frames if args.reset_delay_frames is not None else 45)
    play(
        mode,
        wolf_path,
        sheep_path,
        int(train_config.seed),
        fps,
        show_rays=show_rays,
        show_trails=show_trails,
        reset_delay_frames=reset_delay_frames,
        wolf_source=args.wolf_source or "checkpoint",
        sheep_source=args.sheep_source or "checkpoint",
        env_config=env_config,
        obs_config=obs_config,
        reward_config=reward_config,
        device=str(train_config.device),
        rule_noise=float(train_config.rule_noise),
        rule_avoidance_weight=float(train_config.rule_avoidance_weight),
        rule_chase_weight=float(train_config.rule_chase_weight),
    )


if __name__ == "__main__":
    main()
