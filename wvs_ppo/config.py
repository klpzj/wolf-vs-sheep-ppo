from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict


@dataclass
class EnvConfig:
    width: int = 100
    height: int = 100
    max_episode_steps: int = 500
    seed: int = 42

    wolf_max_accel: float = 0.6
    sheep_max_accel: float = 0.7
    wolf_max_speed: float = 10.0
    sheep_max_speed: float = 8.03
    wolf_radius: float = 5.0
    sheep_radius: float = 3.0
    natural_speed_decay: float = 0.1
    collision_bounce: float = 0.0

    obstacle_count: int = 0
    obstacle_radius_min: float = 10.0
    obstacle_radius_max: float = 20.0
    min_spawn_distance: float = 50.0
    spawn_margin: float = 20.0
    wolf_spawn: list[float] | tuple[float, float] | None = None
    sheep_spawn: list[float] | tuple[float, float] | None = None
    manual_obstacles: list[dict[str, float]] | None = None


@dataclass
class ObsConfig:
    ray_count: int = 16
    fov_sector_count: int = 16
    fov_samples_per_sector: int = 5
    sensor_range: float = 180.0
    near_range: float = 80.0
    reference_episode_steps: float = 500.0
    global_max_agent_speed: float = 10.0
    global_max_relative_speed: float = 20.0
    token_feature_dim: int = 8
    token_count: int = 35

    def __post_init__(self) -> None:
        self.ray_count = max(1, int(self.ray_count))
        self.fov_sector_count = max(1, int(self.fov_sector_count))
        self.fov_samples_per_sector = max(1, int(self.fov_samples_per_sector))
        self.token_feature_dim = 8
        self.token_count = 3 + self.ray_count + self.fov_sector_count


@dataclass
class RewardConfig:
    catch_reward: float = 60.0
    sheep_die_penalty: float = -60.0
    escape_reward: float = 25.0
    wolf_timeout_penalty: float = -8.0

    wolf_alive_penalty: float = -0.005
    sheep_alive_reward: float = 0.02
    # Multiplied by radial collision speed toward a wall/obstacle surface.
    wolf_crash_penalty: float = 0.0
    sheep_crash_penalty: float = -6.0

    wolf_distance_coef: float = 16.0
    wolf_near_distance_coef: float = 8.0
    wolf_near_distance_range: float = 60.0
    wolf_near_distance_power: float = 2.0
    sheep_distance_coef: float = 6.0
    sheep_near_danger_coef: float = 8.0
    sheep_near_danger_range: float = 60.0
    sheep_near_danger_power: float = 2.0
    sheep_clearance_coef: float = 2.0
    # Per-step penalty for staying close to the arena boundary. The penalty is
    # strongest at the wall and decays to 0 outside wall_stick_penalty_range.
    wolf_wall_stick_penalty: float = -0.005
    sheep_wall_stick_penalty: float = -0.02
    wall_stick_penalty_range: float = 12.0
    wall_stick_penalty_power: float = 2.0


@dataclass
class ModelConfig:
    d_model: int = 320
    n_head: int = 8
    n_layer: int = 4
    ff_dim: int = 768
    dropout: float = 0.0


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    learning_rate: float = 3e-5
    ppo_epochs: int = 2
    minibatch_size: int = 256
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    value_clip_eps: float = 0.2
    value_huber_beta: float = 10.0
    max_grad_norm: float = 0.25
    target_kl: float = 0.02


@dataclass
class TrainConfig:
    updates: int = 1000
    rollout_steps: int = 256
    num_envs: int = 8
    # 0 means auto: min(num_envs, cpu_count // 2). 1 keeps serial environment stepping.
    env_workers: int = 4
    env_backend: str = "python"
    native_env_threads: int = 1
    mode: str = "curriculum"
    initial_training_role: str = "wolf"
    switch_interval: int = 25
    save_interval: int = 50
    log_interval: int = 1
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    run_root: str = "runs"
    run_id: str = "auto"
    use_run_dir: bool = True
    resume: bool = False
    device: str = "auto"
    seed: int = 42

    wolf_opponent_source: str = "mix"
    sheep_opponent_source: str = "mix"
    wolf_opponent_checkpoint: str = ""
    sheep_opponent_checkpoint: str = ""

    mix_current_ratio: float = 0.50
    mix_pool_ratio: float = 0.20
    mix_rule_ratio: float = 0.20
    mix_random_ratio: float = 0.10
    mix_checkpoint_ratio: float = 0.0

    pool_max_size: int = 20
    pool_refresh_interval: int = 10
    pool_current_run_only: bool = True
    save_inactive_roles: bool = False
    warmup_opponent_source: str = "random"

    rule_noise: float = 0.05
    rule_avoidance_weight: float = 1.0
    rule_chase_weight: float = 1.0

    win_window: int = 100
    wolf_caught_threshold: float = 0.70
    sheep_timeout_threshold: float = 0.70
    min_updates_before_switch: int = 25

    warmup_wolf_updates: int = 100
    warmup_sheep_updates: int = 100


@dataclass
class RenderConfig:
    fps: int = 60
    background_color: tuple[int, int, int] = (250, 250, 245)
    sidebar_width: int = 280
    show_rays: bool = True
    show_trails: bool = True
    trail_length: int = 44


def dataclass_from_dict(cls, data: Dict[str, Any] | None):
    if not data:
        return cls()
    names = {field.name for field in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


def config_to_dict(*configs: Any) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for cfg in configs:
        merged[cfg.__class__.__name__] = asdict(cfg)
    return merged
