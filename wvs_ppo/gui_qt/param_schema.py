from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from wvs_ppo.config import EnvConfig, ModelConfig, ObsConfig, PPOConfig, RewardConfig, TrainConfig


@dataclass(frozen=True)
class ParamSpec:
    key: str
    group: str
    label_zh: str
    help_zh: str
    value_type: type
    default: object
    cli_flag: str | None
    config_class: str
    choices: tuple[object, ...] = ()
    min_value: float | None = None
    max_value: float | None = None
    advanced: bool = False
    read_only: bool = False
    cli_action: str = "value"
    cli_false_flag: str | None = None
    risk_zh: str = ""


GROUP_LABELS: dict[str, str] = {
    "quick": "快速启动",
    "scale": "训练规模",
    "mode": "训练模式",
    "self_play": "自博弈",
    "ppo": "PPO 优化",
    "model": "模型结构",
    "env": "环境",
    "obs": "观测",
    "reward": "奖励",
    "paths": "路径",
    "checkpoints": "Checkpoint",
    "runtime": "运行控制",
}


def _spec(
    key: str,
    group: str,
    label_zh: str,
    help_zh: str,
    value_type: type,
    default: object,
    cli_flag: str | None,
    config_class: str,
    **kwargs: Any,
) -> ParamSpec:
    return ParamSpec(
        key=key,
        group=group,
        label_zh=label_zh,
        help_zh=help_zh,
        value_type=value_type,
        default=default,
        cli_flag=cli_flag,
        config_class=config_class,
        **kwargs,
    )


PARAM_SPECS: tuple[ParamSpec, ...] = (
    _spec("run_id", "quick", "运行编号", "本次训练输出目录编号；auto 会生成时间戳。", str, TrainConfig.run_id, "--run-id", "TrainConfig"),
    _spec("device", "quick", "计算设备", "auto/cpu/cuda。auto 会在可用时使用 CUDA。", str, TrainConfig.device, "--device", "TrainConfig", choices=("auto", "cpu", "cuda")),
    _spec("updates", "scale", "更新轮数", "PPO 更新总轮数。", int, TrainConfig.updates, "--updates", "TrainConfig", min_value=1),
    _spec("rollout_steps", "scale", "采样步数", "每轮更新前每个环境采样步数。", int, TrainConfig.rollout_steps, "--rollout-steps", "TrainConfig", min_value=1),
    _spec("num_envs", "scale", "环境数量", "并行环境总数。", int, TrainConfig.num_envs, "--num-envs", "TrainConfig", min_value=1),
    _spec("env_workers", "scale", "环境进程数", "Python 后端的环境 worker 进程数；0 表示自动，1 表示串行调试。C++ 后端会忽略该值。", int, TrainConfig.env_workers, "--env-workers", "TrainConfig", min_value=0),
    _spec("env_backend", "scale", "环境后端", "python 使用参考环境；cpp/native 使用 C++ batched 后端。native 是 cpp 的别名。", str, TrainConfig.env_backend, "--env-backend", "TrainConfig", choices=("python", "cpp", "native")),
    _spec("native_env_threads", "scale", "Native 线程数", "C++ 后端内部环境 step 线程数；python 后端不使用该值。", int, TrainConfig.native_env_threads, "--native-env-threads", "TrainConfig", min_value=1),
    _spec("save_interval", "scale", "保存间隔", "每多少 update 保存 checkpoint。", int, TrainConfig.save_interval, "--save-interval", "TrainConfig", min_value=1),
    _spec("log_interval", "scale", "日志间隔", "每多少 update 打印日志。", int, TrainConfig.log_interval, "--log-interval", "TrainConfig", min_value=1),
    _spec("seed", "quick", "随机种子", "同时写入 EnvConfig 和 TrainConfig，用于复现实验；填 -1 则每次启动生成新的根 seed。", int, TrainConfig.seed, "--seed", "TrainConfig"),
    _spec("mode", "mode", "训练模式", "选择同时训练、交替训练、单角色训练、胜率切换或课程学习。", str, TrainConfig.mode, "--mode", "TrainConfig", choices=("both", "alternate", "wolf", "sheep", "win_rate_switch", "curriculum")),
    _spec("initial_training_role", "mode", "初始训练角色", "动态切换模式下先训练谁。", str, TrainConfig.initial_training_role, "--initial-training-role", "TrainConfig", choices=("wolf", "sheep")),
    _spec("switch_interval", "mode", "交替间隔", "alternate 模式下切换训练角色的 update 间隔。", int, TrainConfig.switch_interval, "--switch-interval", "TrainConfig", min_value=1),
    _spec("win_window", "mode", "胜率窗口", "统计 caught/timeout 的 episode 窗口。", int, TrainConfig.win_window, "--win-window", "TrainConfig", min_value=1, advanced=True),
    _spec("wolf_caught_threshold", "mode", "狼抓捕阈值", "win_rate_switch 中狼达到该抓捕率后切换。", float, TrainConfig.wolf_caught_threshold, "--wolf-caught-threshold", "TrainConfig", min_value=0, max_value=1, advanced=True),
    _spec("sheep_timeout_threshold", "mode", "羊逃脱阈值", "win_rate_switch 中羊达到该逃脱率后切换。", float, TrainConfig.sheep_timeout_threshold, "--sheep-timeout-threshold", "TrainConfig", min_value=0, max_value=1, advanced=True),
    _spec("min_updates_before_switch", "mode", "最小切换轮数", "避免胜率切换过早发生。", int, TrainConfig.min_updates_before_switch, "--min-updates-before-switch", "TrainConfig", min_value=1, advanced=True),
    _spec("warmup_wolf_updates", "mode", "狼预热轮数", "curriculum 中先训练狼的轮数。", int, TrainConfig.warmup_wolf_updates, "--warmup-wolf-updates", "TrainConfig", min_value=0),
    _spec("warmup_sheep_updates", "mode", "羊预热轮数", "curriculum 中训练羊的轮数。", int, TrainConfig.warmup_sheep_updates, "--warmup-sheep-updates", "TrainConfig", min_value=0),
    _spec("wolf_opponent_source", "self_play", "狼对手来源", "训练羊时狼策略来源。", str, TrainConfig.wolf_opponent_source, "--wolf-opponent-source", "TrainConfig", choices=("current", "rule", "random", "checkpoint", "pool", "mix")),
    _spec("sheep_opponent_source", "self_play", "羊对手来源", "训练狼时羊策略来源。", str, TrainConfig.sheep_opponent_source, "--sheep-opponent-source", "TrainConfig", choices=("current", "rule", "random", "checkpoint", "pool", "mix")),
    _spec("warmup_opponent_source", "self_play", "预热对手来源", "curriculum 预热阶段的对手来源。", str, TrainConfig.warmup_opponent_source, "--warmup-opponent-source", "TrainConfig", choices=("current", "rule", "random", "checkpoint", "pool", "mix")),
    _spec("wolf_opponent_checkpoint", "self_play", "狼固定对手", "固定狼 checkpoint，source=checkpoint 或 mix checkpoint 使用。", str, TrainConfig.wolf_opponent_checkpoint, "--wolf-opponent-checkpoint", "TrainConfig", advanced=True),
    _spec("sheep_opponent_checkpoint", "self_play", "羊固定对手", "固定羊 checkpoint，source=checkpoint 或 mix checkpoint 使用。", str, TrainConfig.sheep_opponent_checkpoint, "--sheep-opponent-checkpoint", "TrainConfig", advanced=True),
    _spec("mix_current_ratio", "self_play", "当前策略比例", "mix 中使用当前模型的比例。", float, TrainConfig.mix_current_ratio, "--mix-current-ratio", "TrainConfig", min_value=0),
    _spec("mix_pool_ratio", "self_play", "历史池比例", "mix 中使用历史 checkpoint 池的比例。", float, TrainConfig.mix_pool_ratio, "--mix-pool-ratio", "TrainConfig", min_value=0),
    _spec("mix_rule_ratio", "self_play", "规则策略比例", "mix 中使用规则策略的比例。", float, TrainConfig.mix_rule_ratio, "--mix-rule-ratio", "TrainConfig", min_value=0),
    _spec("mix_random_ratio", "self_play", "随机策略比例", "mix 中使用随机策略的比例。", float, TrainConfig.mix_random_ratio, "--mix-random-ratio", "TrainConfig", min_value=0),
    _spec("mix_checkpoint_ratio", "self_play", "固定 checkpoint 比例", "mix 中使用固定 checkpoint 的比例。", float, TrainConfig.mix_checkpoint_ratio, "--mix-checkpoint-ratio", "TrainConfig", min_value=0),
    _spec("pool_max_size", "self_play", "历史池大小", "每个角色最多保留多少历史 checkpoint。", int, TrainConfig.pool_max_size, "--pool-max-size", "TrainConfig", min_value=1, advanced=True),
    _spec("pool_refresh_interval", "self_play", "历史池刷新间隔", "每多少 update 刷新 checkpoint 池。", int, TrainConfig.pool_refresh_interval, "--pool-refresh-interval", "TrainConfig", min_value=0, advanced=True),
    _spec("pool_current_run_only", "self_play", "仅当前运行池", "是否只采样当前 run 的 checkpoint，防止配置不兼容。", bool, TrainConfig.pool_current_run_only, "--pool-current-run-only", "TrainConfig", cli_action="bool_optional", cli_false_flag="--no-pool-current-run-only", advanced=True),
    _spec("save_inactive_roles", "self_play", "保存未训练角色", "保存时是否同时保存未训练角色。", bool, TrainConfig.save_inactive_roles, "--save-inactive-roles", "TrainConfig", cli_action="bool_optional", cli_false_flag="--no-save-inactive-roles", advanced=True),
    _spec("rule_noise", "self_play", "规则噪声", "规则策略随机动作概率。", float, TrainConfig.rule_noise, "--rule-noise", "TrainConfig", min_value=0, max_value=1, advanced=True),
    _spec("rule_avoidance_weight", "self_play", "规则避障权重", "规则策略避障强度。", float, TrainConfig.rule_avoidance_weight, "--rule-avoidance-weight", "TrainConfig", min_value=0, advanced=True),
    _spec("rule_chase_weight", "self_play", "规则追逐权重", "规则策略追逐/逃离强度。", float, TrainConfig.rule_chase_weight, "--rule-chase-weight", "TrainConfig", min_value=0, advanced=True),
    _spec("learning_rate", "ppo", "学习率", "Adam 学习率。", float, PPOConfig.learning_rate, "--lr", "PPOConfig", min_value=0, risk_zh="不稳定时优先降低。"),
    _spec("gamma", "ppo", "折扣因子", "未来奖励折扣。", float, PPOConfig.gamma, "--gamma", "PPOConfig", min_value=0, max_value=1),
    _spec("gae_lambda", "ppo", "GAE 参数", "优势估计平滑参数。", float, PPOConfig.gae_lambda, "--gae-lambda", "PPOConfig", min_value=0, max_value=1),
    _spec("ppo_epochs", "ppo", "PPO 轮数", "每批数据重复优化次数。", int, PPOConfig.ppo_epochs, "--ppo-epochs", "PPOConfig", min_value=1),
    _spec("minibatch_size", "ppo", "小批量大小", "PPO minibatch 大小，不应超过 rollout_steps * num_envs。", int, PPOConfig.minibatch_size, "--minibatch-size", "PPOConfig", min_value=1),
    _spec("clip_eps", "ppo", "策略裁剪", "PPO policy ratio 裁剪范围。", float, PPOConfig.clip_eps, "--clip-eps", "PPOConfig", min_value=0),
    _spec("entropy_coef", "ppo", "熵系数", "鼓励探索。", float, PPOConfig.entropy_coef, "--entropy-coef", "PPOConfig", min_value=0),
    _spec("value_coef", "ppo", "价值损失权重", "value loss 权重。", float, PPOConfig.value_coef, "--value-coef", "PPOConfig", min_value=0),
    _spec("value_clip_eps", "ppo", "价值裁剪", "value function clip。", float, PPOConfig.value_clip_eps, "--value-clip-eps", "PPOConfig", min_value=0),
    _spec("value_huber_beta", "ppo", "Huber 阈值", "value loss 使用 Huber 的 beta。", float, PPOConfig.value_huber_beta, "--value-huber-beta", "PPOConfig", min_value=0, advanced=True),
    _spec("max_grad_norm", "ppo", "梯度裁剪", "防止梯度爆炸。", float, PPOConfig.max_grad_norm, "--max-grad-norm", "PPOConfig", min_value=0, advanced=True),
    _spec("target_kl", "ppo", "KL 阈值", "PPO 早停阈值。", float, PPOConfig.target_kl, "--target-kl", "PPOConfig", min_value=0, advanced=True),
    _spec("d_model", "model", "隐藏维度", "Transformer token embedding 维度，必须能被 n_head 整除。", int, ModelConfig.d_model, "--d-model", "ModelConfig", min_value=1),
    _spec("n_head", "model", "注意力头数", "Multi-head attention 头数。", int, ModelConfig.n_head, "--n-head", "ModelConfig", min_value=1),
    _spec("n_layer", "model", "层数", "Transformer encoder 层数。", int, ModelConfig.n_layer, "--n-layer", "ModelConfig", min_value=1),
    _spec("ff_dim", "model", "前馈维度", "Transformer FFN 维度。", int, ModelConfig.ff_dim, "--ff-dim", "ModelConfig", min_value=1),
    _spec("dropout", "model", "Dropout", "训练正则化比例。", float, ModelConfig.dropout, "--dropout", "ModelConfig", min_value=0, max_value=1),
    _spec("width", "env", "地图宽度", "环境宽度。", int, EnvConfig.width, "--env-width", "EnvConfig", min_value=1),
    _spec("height", "env", "地图高度", "环境高度。", int, EnvConfig.height, "--env-height", "EnvConfig", min_value=1),
    _spec("max_episode_steps", "env", "最大局长", "单局最大步数，决定 timeout 条件。", int, EnvConfig.max_episode_steps, "--max-episode-steps", "EnvConfig", min_value=1),
    _spec("wolf_max_accel", "env", "狼最大加速度", "狼动作缩放。", float, EnvConfig.wolf_max_accel, "--wolf-max-accel", "EnvConfig", min_value=0),
    _spec("sheep_max_accel", "env", "羊最大加速度", "羊动作缩放。", float, EnvConfig.sheep_max_accel, "--sheep-max-accel", "EnvConfig", min_value=0),
    _spec("wolf_max_speed", "env", "狼最大速度", "狼速度上限。", float, EnvConfig.wolf_max_speed, "--wolf-max-speed", "EnvConfig", min_value=0),
    _spec("sheep_max_speed", "env", "羊最大速度", "羊速度上限。", float, EnvConfig.sheep_max_speed, "--sheep-max-speed", "EnvConfig", min_value=0),
    _spec("wolf_radius", "env", "狼半径", "狼碰撞半径。", float, EnvConfig.wolf_radius, "--wolf-radius", "EnvConfig", min_value=0),
    _spec("sheep_radius", "env", "羊半径", "羊碰撞半径。", float, EnvConfig.sheep_radius, "--sheep-radius", "EnvConfig", min_value=0),
    _spec("natural_speed_decay", "env", "速度衰减", "自然阻尼。", float, EnvConfig.natural_speed_decay, "--natural-speed-decay", "EnvConfig", min_value=0),
    _spec("collision_bounce", "env", "碰撞反弹", "墙体和障碍的法向反弹系数，0 为贴墙滑动，1 为镜像弹跳。", float, EnvConfig.collision_bounce, "--collision-bounce", "EnvConfig", min_value=0, max_value=1, advanced=True),
    _spec("obstacle_count", "env", "障碍数量", "地图障碍数。", int, EnvConfig.obstacle_count, "--obstacles", "EnvConfig", min_value=0),
    _spec("obstacle_radius_min", "env", "最小障碍半径", "障碍半径下限。", float, EnvConfig.obstacle_radius_min, "--obstacle-radius-min", "EnvConfig", min_value=0),
    _spec("obstacle_radius_max", "env", "最大障碍半径", "障碍半径上限。", float, EnvConfig.obstacle_radius_max, "--obstacle-radius-max", "EnvConfig", min_value=0),
    _spec("min_spawn_distance", "env", "出生最小距离", "狼羊初始最小距离。", float, EnvConfig.min_spawn_distance, "--min-spawn-distance", "EnvConfig", min_value=0),
    _spec("spawn_margin", "env", "出生边距", "出生点距离边界的最小距离。", float, EnvConfig.spawn_margin, "--spawn-margin", "EnvConfig", min_value=0),
    _spec("ray_count", "obs", "射线数量", "传感器射线 token 数；改变会影响 obs shape。", int, ObsConfig.ray_count, "--ray-count", "ObsConfig", min_value=1),
    _spec("fov_sector_count", "obs", "视野扇区数", "FOV occupancy token 数；改变会影响 obs shape。", int, ObsConfig.fov_sector_count, "--fov-sector-count", "ObsConfig", min_value=1),
    _spec("fov_samples_per_sector", "obs", "扇区采样数", "每个扇区检测采样数。", int, ObsConfig.fov_samples_per_sector, "--fov-samples-per-sector", "ObsConfig", min_value=1),
    _spec("sensor_range", "obs", "传感器范围", "射线最大探测距离。", float, ObsConfig.sensor_range, "--sensor-range", "ObsConfig", min_value=0),
    _spec("near_range", "obs", "近距离范围", "对手相对位置归一化尺度。", float, ObsConfig.near_range, "--near-range", "ObsConfig", min_value=0),
    _spec("reference_episode_steps", "obs", "时间参考步数", "时间 token 归一化参考值。", float, ObsConfig.reference_episode_steps, "--reference-episode-steps", "ObsConfig", min_value=0),
    _spec("global_max_agent_speed", "obs", "自身速度尺度", "自身速度归一化尺度。", float, ObsConfig.global_max_agent_speed, "--global-max-agent-speed", "ObsConfig", min_value=0),
    _spec("global_max_relative_speed", "obs", "相对速度尺度", "相对速度归一化尺度。", float, ObsConfig.global_max_relative_speed, "--global-max-relative-speed", "ObsConfig", min_value=0),
    _spec("token_feature_dim", "obs", "token 特征维度", "只读，固定为 8。", int, ObsConfig.token_feature_dim, None, "ObsConfig", read_only=True),
    _spec("token_count", "obs", "token 数量", "只读，由 3 + ray + fov 决定。", int, ObsConfig.token_count, None, "ObsConfig", read_only=True),
    _spec("catch_reward", "reward", "抓捕奖励", "狼抓到羊的终局奖励。", float, RewardConfig.catch_reward, "--catch-reward", "RewardConfig", risk_zh="过大会压制过程奖励。"),
    _spec("sheep_die_penalty", "reward", "羊死亡惩罚", "羊被抓时惩罚。", float, RewardConfig.sheep_die_penalty, "--sheep-die-penalty", "RewardConfig"),
    _spec("escape_reward", "reward", "逃脱奖励", "羊撑到 timeout 的奖励。", float, RewardConfig.escape_reward, "--escape-reward", "RewardConfig"),
    _spec("wolf_timeout_penalty", "reward", "狼超时惩罚", "狼未抓到羊的惩罚。", float, RewardConfig.wolf_timeout_penalty, "--wolf-timeout-penalty", "RewardConfig"),
    _spec("wolf_alive_penalty", "reward", "狼每步惩罚", "鼓励狼尽快抓捕。", float, RewardConfig.wolf_alive_penalty, "--wolf-alive-penalty", "RewardConfig", risk_zh="绝对值过大可能导致冲撞。"),
    _spec("sheep_alive_reward", "reward", "羊每步奖励", "鼓励羊拖延生存。", float, RewardConfig.sheep_alive_reward, "--sheep-alive-reward", "RewardConfig", risk_zh="过大可能只奖励拖延。"),
    _spec("wolf_crash_penalty", "reward", "狼碰撞惩罚", "狼撞墙/障碍惩罚，乘碰撞速度。", float, RewardConfig.wolf_crash_penalty, "--wolf-crash-penalty", "RewardConfig"),
    _spec("sheep_crash_penalty", "reward", "羊碰撞惩罚", "羊撞墙/障碍惩罚，乘碰撞速度。", float, RewardConfig.sheep_crash_penalty, "--sheep-crash-penalty", "RewardConfig", risk_zh="绝对值过大可能让羊过度保守。"),
    _spec("wolf_distance_coef", "reward", "狼距离奖励系数", "奖励狼缩短归一化距离。", float, RewardConfig.wolf_distance_coef, "--wolf-distance-coef", "RewardConfig", risk_zh="过大可能忽略避障。"),
    _spec("wolf_near_distance_coef", "reward", "狼近距奖励系数", "近距离逼近的高阶奖励。", float, RewardConfig.wolf_near_distance_coef, "--wolf-near-distance-coef", "RewardConfig"),
    _spec("wolf_near_distance_range", "reward", "狼近距范围", "狼近距离塑形生效范围。", float, RewardConfig.wolf_near_distance_range, "--wolf-near-distance-range", "RewardConfig"),
    _spec("wolf_near_distance_power", "reward", "狼近距曲线幂次", "控制近距离奖励曲线。", float, RewardConfig.wolf_near_distance_power, "--wolf-near-distance-power", "RewardConfig"),
    _spec("sheep_distance_coef", "reward", "羊距离奖励系数", "奖励羊拉开归一化距离。", float, RewardConfig.sheep_distance_coef, "--sheep-distance-coef", "RewardConfig"),
    _spec("sheep_near_danger_coef", "reward", "羊近险奖励系数", "奖励羊降低近距离危险。", float, RewardConfig.sheep_near_danger_coef, "--sheep-near-danger-coef", "RewardConfig"),
    _spec("sheep_near_danger_range", "reward", "羊近险范围", "羊近距离危险范围。", float, RewardConfig.sheep_near_danger_range, "--sheep-near-danger-range", "RewardConfig"),
    _spec("sheep_near_danger_power", "reward", "羊近险曲线幂次", "控制危险曲线形状。", float, RewardConfig.sheep_near_danger_power, "--sheep-near-danger-power", "RewardConfig"),
    _spec("sheep_clearance_coef", "reward", "羊安全距离系数", "奖励羊远离边界/障碍。", float, RewardConfig.sheep_clearance_coef, "--sheep-clearance-coef", "RewardConfig"),
    _spec("wolf_wall_stick_penalty", "reward", "狼贴墙惩罚", "狼靠近边界时的每步惩罚，进入贴墙范围后按曲线扣分。", float, RewardConfig.wolf_wall_stick_penalty, "--wolf-wall-stick-penalty", "RewardConfig", risk_zh="绝对值过大可能让狼放弃沿墙追击。"),
    _spec("sheep_wall_stick_penalty", "reward", "羊贴墙惩罚", "羊靠近边界时的每步惩罚，进入贴墙范围后按曲线扣分。", float, RewardConfig.sheep_wall_stick_penalty, "--sheep-wall-stick-penalty", "RewardConfig", risk_zh="绝对值过大可能让羊忽略躲避狼。"),
    _spec("wall_stick_penalty_range", "reward", "贴墙惩罚范围", "距离边界小于该像素距离时触发贴墙惩罚。", float, RewardConfig.wall_stick_penalty_range, "--wall-stick-penalty-range", "RewardConfig", min_value=0),
    _spec("wall_stick_penalty_power", "reward", "贴墙惩罚曲线幂次", "控制贴墙惩罚从边界向外衰减的曲线。", float, RewardConfig.wall_stick_penalty_power, "--wall-stick-penalty-power", "RewardConfig", min_value=1, advanced=True),
    _spec("run_root", "paths", "运行根目录", "所有 run 输出根目录。", str, TrainConfig.run_root, "--run-root", "TrainConfig"),
    _spec("use_run_dir", "paths", "使用独立运行目录", "是否写到 runs/<run_id>/。", bool, TrainConfig.use_run_dir, "--no-run-dir", "TrainConfig", cli_action="store_false"),
    _spec("resume", "paths", "续写日志", "是否追加到已有 train.csv。", bool, TrainConfig.resume, "--resume", "TrainConfig", cli_action="store_true"),
    _spec("checkpoint_dir", "paths", "Checkpoint 目录", "checkpoint 输出目录；相对路径会放入 run 目录。", str, TrainConfig.checkpoint_dir, "--checkpoint-dir", "TrainConfig"),
    _spec("log_dir", "paths", "日志目录", "train.csv 输出目录；相对路径会放入 run 目录。", str, TrainConfig.log_dir, "--log-dir", "TrainConfig"),
    _spec("use_latest_checkpoints", "checkpoints", "使用最新 checkpoints", "开启后自动选择当前 checkpoint_dir/run_root 中最新的 wolf/sheep 初始化 checkpoint，并在开始训练前刷新。", bool, False, None, "Checkpoints"),
    _spec("wolf_checkpoint", "checkpoints", "初始化狼 checkpoint", "可选的狼模型初始化 checkpoint。", str, "", "--wolf", "Checkpoints"),
    _spec("sheep_checkpoint", "checkpoints", "初始化羊 checkpoint", "可选的羊模型初始化 checkpoint。", str, "", "--sheep", "Checkpoints"),
    _spec("stop_file", "runtime", "停止文件", "存在时训练会在当前 update 结束后保存并退出。", str, "", "--stop-file", "Runtime", advanced=True),
)

PARAMS_BY_KEY: dict[str, ParamSpec] = {spec.key: spec for spec in PARAM_SPECS}
DEFAULT_VALUES: dict[str, object] = {spec.key: spec.default for spec in PARAM_SPECS}


def specs_for_group(group: str) -> tuple[ParamSpec, ...]:
    return tuple(spec for spec in PARAM_SPECS if spec.group == group)


def editable_specs() -> tuple[ParamSpec, ...]:
    return tuple(spec for spec in PARAM_SPECS if not spec.read_only)
