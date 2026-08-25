# 训练 GUI 完整改版设计文档

## 1. 背景

当前项目的训练后端已经从早期离散动作 PPO 迭代为连续二维加速度动作、自博弈 checkpoint 池、35x8 token 观测、近距离奖励塑形和更强的 PPO 稳定性保护。训练 GUI 已迁移到 `wvs_ppo/gui_qt/`，默认入口为 Qt 控制台；无 X11 转发的 SSH 场景使用 curses 终端训练面板。

这导致 GUI 与训练后端之间出现以下不匹配：

- GUI 参数没有完整覆盖训练 CLI。
- GUI 不能配置 `RewardConfig`，也不能配置大部分 `EnvConfig` / `ObsConfig`。
- 新增稳定性指标没有进入实时图表。
- 参数中文解释、风险提示、预设和配置复现能力不足。
- 参数定义、UI 布局、命令生成三处手写，后续继续漂移。

本文件给出一版完整改版方案，目标是把训练 GUI 升级为可长期维护的训练控制台。

## 2. 改版目标

### 2.1 功能目标

- 覆盖全部训练参数，包括训练规模、训练模式、自博弈、PPO、模型、环境、观测、奖励、路径和 checkpoint。
- 每个参数都有中文名称、中文解释、默认值、输入类型、校验规则和必要的风险提示。
- 支持奖励配置编辑、奖励预设保存/加载、奖励参数风险提示。
- 支持实时图表，覆盖性能、胜负、碰撞、回报、PPO loss、稳定性、对手来源。
- 支持训练进程启动、优雅停止、强制停止、失败状态提示。
- 支持 checkpoint 兼容性检查，避免加载旧离散动作模型或 shape 不兼容模型。
- 支持配置保存、加载、复制命令、从历史 run 恢复配置。

### 2.2 工程目标

- 用统一参数 schema 驱动 UI、命令生成、参数校验、中文说明、配置保存。
- 拆分进程管理、指标读取、图表渲染、checkpoint 检查、运行历史。
- 移除旧 Tkinter 训练 GUI，避免维护两套训练控制台。
- 新版 GUI 不直接调用训练函数，而是继续通过独立训练进程运行，避免 UI 崩溃影响训练状态。

## 3. 当前状态总结

### 3.1 当前训练 GUI

当前 GUI 文件：

- `wvs_ppo/gui_qt/`
- `scripts/train_gui.py`
- `scripts/train_gui_qt.py`
- `wvs_ppo/runners/train_cli.py`
- `scripts/train_cli.py`

当前 GUI 主要结构：

- Qt 控制台：创建参数表单、构造命令、启动子进程、读取 stdout、停止训练、展示实时指标和运行历史。
- curses 终端面板：在无图形环境中提供参数编辑、配置校验、checkpoint 检查、日志和停止控制。

已解决的旧版核心问题：

- 变量初始化在 `_build_ui()` 中硬编码。
- 表单行配置在 `row_specs` 中硬编码。
- `build_command()` 再次硬编码 CLI 参数。
- 新参数需要至少改三处，容易漏。

### 3.2 当前训练 CLI 已支持的参数

当前 CLI 入口在 `wvs_ppo/runners/train.py` 的 `build_arg_parser()`。现有 CLI 已支持如下类型参数：

- 训练规模：`updates`、`rollout_steps`、`num_envs`、`env_workers`
- 模式：`mode`、`initial_training_role`、`switch_interval`
- 路径：`checkpoint_dir`、`log_dir`、`run_root`、`run_id`、`no_run_dir`、`resume`
- PPO：`lr`、`ppo_epochs`、`minibatch_size`、`clip_eps`、`entropy_coef`、`value_coef`、`value_clip_eps`、`value_huber_beta`、`max_grad_norm`
- 模型：`d_model`、`n_head`、`n_layer`、`ff_dim`、`dropout`
- 部分环境：`max_episode_steps`、`obstacles`
- checkpoint：`wolf`、`sheep`
- 自博弈：对手来源、mix ratios、pool、rule 策略、课程学习和 win-rate switch 参数
- 停止文件：`stop_file`

当前 GUI 未覆盖的 CLI 参数：

- `--no-run-dir`
- `--resume`
- `--value-huber-beta`
- `--max-grad-norm`
- `--pool-current-run-only`
- `--save-inactive-roles`

### 3.3 当前后端仍未暴露给 CLI/GUI 的配置

`EnvConfig` 中仅 `max_episode_steps` 和 `obstacle_count` 间接暴露；以下字段未暴露：

- `width`
- `height`
- `wolf_max_accel`
- `sheep_max_accel`
- `wolf_max_speed`
- `sheep_max_speed`
- `wolf_radius`
- `sheep_radius`
- `natural_speed_decay`
- `obstacle_radius_min`
- `obstacle_radius_max`
- `min_spawn_distance`
- `spawn_margin`

`ObsConfig` 目前全部没有 CLI/GUI 入口：

- `ray_count`
- `fov_sector_count`
- `fov_samples_per_sector`
- `sensor_range`
- `near_range`
- `reference_episode_steps`
- `global_max_agent_speed`
- `global_max_relative_speed`
- `token_feature_dim`
- `token_count`

`RewardConfig` 目前全部没有 CLI/GUI 入口：

- `catch_reward`
- `sheep_die_penalty`
- `escape_reward`
- `wolf_timeout_penalty`
- `wolf_alive_penalty`
- `sheep_alive_reward`
- `wolf_crash_penalty`
- `sheep_crash_penalty`
- `wolf_distance_coef`
- `wolf_near_distance_coef`
- `wolf_near_distance_range`
- `wolf_near_distance_power`
- `sheep_distance_coef`
- `sheep_near_danger_coef`
- `sheep_near_danger_range`
- `sheep_near_danger_power`
- `sheep_clearance_coef`

`PPOConfig` 中当前 CLI 仍未暴露：

- `gamma`
- `gae_lambda`
- `target_kl`

## 4. 技术选型

### 4.1 推荐方案：PySide6 + pyqtgraph

推荐将训练 GUI 更换为：

- PySide6：桌面 GUI 框架。
- pyqtgraph：实时图表。

推荐理由：

- PySide6 的 `QProcess` 很适合管理训练子进程、读取 stdout/stderr、进程完成信号。
- Qt 对复杂表单、分组、树形导航、Dock、表格、菜单、状态栏的支持明显强于 Tkinter。
- pyqtgraph 适合实时曲线，处理大量数据点比 Tkinter Canvas 更可靠。
- 本项目以本地训练控制为主，桌面应用比 Web 应用更自然，尤其是本地选择 checkpoint、打开目录、停止子进程这些操作。

官方参考：

- Qt for Python / PySide6: <https://doc.qt.io/qtforpython-6/>
- QProcess: <https://doc.qt.io/qtforpython-6/PySide6/QtCore/QProcess.html>
- pyqtgraph PlotWidget: <https://pyqtgraph.readthedocs.io/en/latest/api_reference/widgets/plotwidget.html>

### 4.2 备选方案

| 方案 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- |
| 继续 Tkinter | 无新增依赖，迁移成本低 | 图表、布局、状态管理弱，继续堆功能会失控 | 不建议作为完整改版路线 |
| CustomTkinter | 外观更现代，成本低 | 底层仍是 Tkinter，不能根治架构问题 | 只适合作为短期美化 |
| NiceGUI / Dash / Streamlit | 适合远程浏览器监控 | 本地进程、目录、文件选择体验较弱 | 若未来做远程训练控制可另起 Web 控制台 |
| PySide6 + pyqtgraph | 桌面体验强，适合实时训练控制 | 新增依赖较大 | 推荐 |

## 5. 总体架构

建议新增包：

```text
wvs_ppo/gui_qt/
  __init__.py
  app.py
  main_window.py
  param_schema.py
  config_model.py
  command_builder.py
  process_manager.py
  metrics_store.py
  charts.py
  checkpoint_inspector.py
  run_store.py
  presets.py
  widgets/
    __init__.py
    parameter_form.py
    reward_editor.py
    metric_dashboard.py
    log_viewer.py
    run_history.py
```

训练 GUI 入口：

```text
scripts/train_gui.py
scripts/train_gui_qt.py
scripts/train_cli.py
```

`scripts/train_gui.py` 和 `scripts/train_gui_qt.py` 都指向 Qt GUI；`scripts/train_cli.py` 保留为终端训练面板。旧 Tkinter 训练 GUI 不再保留。

### 5.1 模块职责

| 模块 | 职责 |
| --- | --- |
| `param_schema.py` | 定义全部参数的唯一元数据来源，包括中文说明、类型、默认值、分组、CLI flag、校验规则 |
| `config_model.py` | 将 UI 值转换为 dataclass 或 JSON 配置 |
| `command_builder.py` | 根据 schema 和当前配置生成训练命令 |
| `process_manager.py` | 使用 `QProcess` 管理训练进程、停止文件、stdout/stderr、退出码 |
| `metrics_store.py` | 增量读取 `train.csv`，维护最近 N 行指标 |
| `charts.py` | 实时图表、指标卡片、曲线分组 |
| `checkpoint_inspector.py` | 读取 checkpoint metadata，检查 action_dim、obs_shape、role、config_hash |
| `run_store.py` | 扫描 `runs/*`，管理运行历史、配置快照、最近 checkpoint |
| `presets.py` | 管理训练预设、奖励预设、用户自定义预设 |

## 6. 训练后端改造要求

完整 GUI 依赖训练后端先具备完整参数入口。建议先改 `wvs_ppo/runners/train.py`。

### 6.1 补齐 CLI 参数

新增 `EnvConfig` 参数：

- `--env-width`
- `--env-height`
- `--wolf-max-accel`
- `--sheep-max-accel`
- `--wolf-max-speed`
- `--sheep-max-speed`
- `--wolf-radius`
- `--sheep-radius`
- `--natural-speed-decay`
- `--obstacle-radius-min`
- `--obstacle-radius-max`
- `--min-spawn-distance`
- `--spawn-margin`

新增 `ObsConfig` 参数：

- `--ray-count`
- `--fov-sector-count`
- `--fov-samples-per-sector`
- `--sensor-range`
- `--near-range`
- `--reference-episode-steps`
- `--global-max-agent-speed`
- `--global-max-relative-speed`

新增 `RewardConfig` 参数：

- `--catch-reward`
- `--sheep-die-penalty`
- `--escape-reward`
- `--wolf-timeout-penalty`
- `--wolf-alive-penalty`
- `--sheep-alive-reward`
- `--wolf-crash-penalty`
- `--sheep-crash-penalty`
- `--wolf-distance-coef`
- `--wolf-near-distance-coef`
- `--wolf-near-distance-range`
- `--wolf-near-distance-power`
- `--sheep-distance-coef`
- `--sheep-near-danger-coef`
- `--sheep-near-danger-range`
- `--sheep-near-danger-power`
- `--sheep-clearance-coef`

新增 `PPOConfig` 参数：

- `--gamma`
- `--gae-lambda`
- `--target-kl`

### 6.2 支持 JSON 配置

建议新增：

- `--config-json PATH`：从 JSON 加载完整训练配置。
- `--dump-effective-config PATH`：输出最终生效配置。
- `--dry-run-config`：只校验配置和打印命令，不启动训练。

推荐配置结构：

```json
{
  "EnvConfig": {},
  "ObsConfig": {},
  "RewardConfig": {},
  "ModelConfig": {},
  "PPOConfig": {},
  "TrainConfig": {},
  "Checkpoints": {
    "wolf": "",
    "sheep": ""
  }
}
```

每次 GUI 启动训练时建议写入：

```text
runs/<run_id>/gui_config.json
runs/<run_id>/command.txt
runs/<run_id>/resolved_config.json
```

## 7. 参数分类与中文说明

### 7.1 启动与运行

| 字段 | 中文名 | 说明 | 默认值 | 建议 |
| --- | --- | --- | --- | --- |
| `run_id` | 运行编号 | 本次训练输出目录编号 | `auto` | GUI 默认生成时间戳，不建议展示为 `auto` |
| `run_root` | 运行根目录 | 所有 run 输出根目录 | `runs` | 默认即可 |
| `use_run_dir` | 使用独立运行目录 | 是否写到 `runs/<run_id>/` | `True` | 建议开启 |
| `resume` | 续写日志 | 是否追加到已有 `train.csv` | `False` | 继续训练同一 run 时开启 |
| `device` | 计算设备 | `auto/cpu/cuda` | `auto` | 有 CUDA 时用 `auto` |
| `seed` | 随机种子 | 控制可复现性 | `42` | 实验对比时固定 |

### 7.2 训练规模

| 字段 | 中文名 | 说明 | 默认值 | 建议 |
| --- | --- | --- | --- | --- |
| `updates` | 更新轮数 | PPO 更新总轮数 | `1000` | smoke test 用 1-3 |
| `rollout_steps` | 采样步数 | 每轮更新前每个环境采样步数 | `256` | 过小会噪声大 |
| `num_envs` | 环境数量 | 并行环境总数 | `4` | GPU 训练可提高 |
| `env_workers` | 环境进程数 | `0` 自动，`1` 串行 | `0` | 调试用 1 |
| `save_interval` | 保存间隔 | 每多少 update 保存 checkpoint | `50` | 长训练可降低频率 |
| `log_interval` | 日志间隔 | 每多少 update 打印日志 | `1` | GUI 实时监控建议 1 |

### 7.3 训练模式

| 字段 | 中文名 | 说明 | 默认值 | 建议 |
| --- | --- | --- | --- | --- |
| `mode` | 训练模式 | `both/alternate/wolf/sheep/win_rate_switch/curriculum` | `alternate` | 自博弈推荐 alternate 或 curriculum |
| `initial_training_role` | 初始训练角色 | 动态切换模式下先训练谁 | `wolf` | 默认即可 |
| `switch_interval` | 交替间隔 | alternate 模式下切换训练角色间隔 | `25` | 太小可能不稳定 |
| `win_window` | 胜率窗口 | 统计 caught/timeout 的 episode 窗口 | `100` | 越大越平滑 |
| `wolf_caught_threshold` | 狼抓捕阈值 | 狼达到该抓捕率后切换 | `0.70` | win_rate_switch 使用 |
| `sheep_timeout_threshold` | 羊逃脱阈值 | 羊达到该逃脱率后切换 | `0.70` | win_rate_switch 使用 |
| `min_updates_before_switch` | 最小切换轮数 | 避免过早切换角色 | `25` | 默认即可 |
| `warmup_wolf_updates` | 狼预热轮数 | curriculum 中先训练狼的轮数 | `100` | 课程学习使用 |
| `warmup_sheep_updates` | 羊预热轮数 | curriculum 中训练羊的轮数 | `100` | 课程学习使用 |

### 7.4 自博弈与对手

| 字段 | 中文名 | 说明 | 默认值 | 建议 |
| --- | --- | --- | --- | --- |
| `wolf_opponent_source` | 狼对手来源 | 训练羊时狼策略来源 | `mix` | 自博弈推荐 mix |
| `sheep_opponent_source` | 羊对手来源 | 训练狼时羊策略来源 | `mix` | 自博弈推荐 mix |
| `warmup_opponent_source` | 预热对手来源 | curriculum 预热阶段对手来源 | `rule` | 默认适合启动 |
| `wolf_opponent_checkpoint` | 狼固定对手 | 固定狼 checkpoint | 空 | source=checkpoint 时使用 |
| `sheep_opponent_checkpoint` | 羊固定对手 | 固定羊 checkpoint | 空 | source=checkpoint 时使用 |
| `mix_current_ratio` | 当前策略比例 | mix 中使用当前模型比例 | `0.50` | 维持自博弈 |
| `mix_pool_ratio` | 历史池比例 | mix 中使用历史 checkpoint 比例 | `0.20` | 提升鲁棒性 |
| `mix_rule_ratio` | 规则策略比例 | mix 中使用启发式规则比例 | `0.20` | 稳定早期训练 |
| `mix_random_ratio` | 随机策略比例 | mix 中使用随机策略比例 | `0.10` | 保持探索 |
| `mix_checkpoint_ratio` | 固定 checkpoint 比例 | mix 中固定 checkpoint 比例 | `0.0` | 有基准模型时开启 |
| `pool_max_size` | 历史池大小 | 每个角色最多保留多少历史 checkpoint | `20` | 默认即可 |
| `pool_refresh_interval` | 历史池刷新间隔 | 每多少 update 刷新 pool | `10` | 默认即可 |
| `pool_current_run_only` | 仅当前运行池 | 是否只采样当前 run 的 checkpoint | `True` | 推荐开启，防止配置不兼容 |
| `save_inactive_roles` | 保存未训练角色 | 保存时是否同时保存未训练角色 | `False` | 需要成对 checkpoint 时开启 |
| `rule_noise` | 规则噪声 | 规则策略随机动作概率 | `0.05` | 过大规则策略会变差 |
| `rule_avoidance_weight` | 规则避障权重 | 规则策略避障强度 | `1.0` | 过低容易撞 |
| `rule_chase_weight` | 规则追逐权重 | 规则策略追逐/逃离强度 | `1.0` | 默认即可 |

### 7.5 PPO 优化

| 字段 | 中文名 | 说明 | 默认值 | 建议 |
| --- | --- | --- | --- | --- |
| `learning_rate` / `lr` | 学习率 | Adam 学习率 | `3e-5` | 不稳定时降低 |
| `gamma` | 折扣因子 | 未来奖励折扣 | `0.99` | 默认即可 |
| `gae_lambda` | GAE 参数 | 优势估计平滑 | `0.95` | 默认即可 |
| `ppo_epochs` | PPO 轮数 | 每批数据重复优化次数 | `4` | 过大易过拟合 |
| `minibatch_size` | 小批量大小 | PPO minibatch 大小 | `256` | 不应超过总 batch |
| `clip_eps` | 策略裁剪 | PPO policy ratio 裁剪 | `0.2` | 默认常用 |
| `entropy_coef` | 熵系数 | 鼓励探索 | `0.01` | 行为过随机时降低 |
| `value_coef` | 价值损失权重 | value loss 权重 | `0.5` | 默认即可 |
| `value_clip_eps` | 价值裁剪 | value function clip | `0.2` | 默认即可 |
| `value_huber_beta` | Huber 阈值 | value loss 使用 Huber 的 beta | `10.0` | 奖励尺度大时有用 |
| `max_grad_norm` | 梯度裁剪 | 防止梯度爆炸 | `0.25` | 不稳定时降低 |
| `target_kl` | KL 阈值 | PPO 早停阈值 | `0.03` | KL 过高时降低 |

### 7.6 模型结构

| 字段 | 中文名 | 说明 | 默认值 | 建议 |
| --- | --- | --- | --- | --- |
| `d_model` | 隐藏维度 | Transformer token embedding 维度 | `320` | 必须能被 `n_head` 整除 |
| `n_head` | 注意力头数 | Multi-head attention 头数 | `8` | `d_model % n_head == 0` |
| `n_layer` | 层数 | Transformer encoder 层数 | `4` | 更大更慢 |
| `ff_dim` | 前馈维度 | Transformer FFN 维度 | `768` | 常为 `2-4 * d_model` |
| `dropout` | Dropout | 训练正则化 | `0.0` | RL 中通常较低 |

### 7.7 环境配置

| 字段 | 中文名 | 说明 | 默认值 | 建议 |
| --- | --- | --- | --- | --- |
| `width` | 地图宽度 | 环境宽度 | `500` | 改变会影响策略难度 |
| `height` | 地图高度 | 环境高度 | `500` | 改变会影响策略难度 |
| `max_episode_steps` | 最大局长 | 单局最大步数 | `500` | 决定 timeout 条件 |
| `wolf_max_accel` | 狼最大加速度 | 狼动作缩放 | `0.6` | 影响追捕能力 |
| `sheep_max_accel` | 羊最大加速度 | 羊动作缩放 | `0.7` | 影响逃脱能力 |
| `wolf_max_speed` | 狼最大速度 | 狼速度上限 | `10.0` | 狼通常略快 |
| `sheep_max_speed` | 羊最大速度 | 羊速度上限 | `8.03` | 与平衡性相关 |
| `wolf_radius` | 狼半径 | 碰撞半径 | `5.0` | 影响抓捕半径 |
| `sheep_radius` | 羊半径 | 碰撞半径 | `3.0` | 影响抓捕半径 |
| `natural_speed_decay` | 速度衰减 | 自然阻尼 | `0.1` | 过低会惯性大 |
| `obstacle_count` | 障碍数量 | 地图障碍数 | `10` | 影响避障难度 |
| `obstacle_radius_min` | 最小障碍半径 | 障碍半径下限 | `10.0` | 应小于 max |
| `obstacle_radius_max` | 最大障碍半径 | 障碍半径上限 | `20.0` | 应大于 min |
| `min_spawn_distance` | 出生最小距离 | 狼羊初始最小距离 | `150.0` | 太小会早期被抓 |
| `spawn_margin` | 出生边距 | 出生点距离边界的最小距离 | `20.0` | 防止出生贴边 |

### 7.8 观测配置

| 字段 | 中文名 | 说明 | 默认值 | 建议 |
| --- | --- | --- | --- | --- |
| `ray_count` | 射线数量 | 传感器射线 token 数 | `16` | 改变会导致 obs shape 变化 |
| `fov_sector_count` | 视野扇区数 | FOV occupancy token 数 | `16` | 改变会导致 obs shape 变化 |
| `fov_samples_per_sector` | 扇区采样数 | 每个扇区检测采样数 | `5` | 越大越慢 |
| `sensor_range` | 传感器范围 | 射线最大探测距离 | `180.0` | 影响障碍感知 |
| `near_range` | 近距离范围 | 对手相对位置归一化尺度 | `80.0` | 与奖励近距离塑形相关 |
| `reference_episode_steps` | 时间参考步数 | 时间 token 归一化参考值 | `500.0` | 通常等于最大局长 |
| `global_max_agent_speed` | 自身速度尺度 | 自身速度归一化尺度 | `10.0` | 通常等于最大速度上界 |
| `global_max_relative_speed` | 相对速度尺度 | 相对速度归一化尺度 | `20.0` | 通常为速度上界之和 |
| `token_feature_dim` | token 特征维度 | 只读，固定为 8 | `8` | 不建议编辑 |
| `token_count` | token 数量 | 只读，由 `3 + ray + fov` 决定 | `35` | 不建议直接编辑 |

### 7.9 奖励配置

| 字段 | 中文名 | 说明 | 默认值 | 建议 |
| --- | --- | --- | --- | --- |
| `catch_reward` | 抓捕奖励 | 狼抓到羊的终局奖励 | `30.0` | 过大会压制过程奖励 |
| `sheep_die_penalty` | 羊死亡惩罚 | 羊被抓时惩罚 | `-30.0` | 通常与抓捕奖励对称 |
| `escape_reward` | 逃脱奖励 | 羊撑到 timeout 的奖励 | `30.0` | 与抓捕奖励平衡 |
| `wolf_timeout_penalty` | 狼超时惩罚 | 狼未抓到羊的惩罚 | `-10.0` | 可小于羊逃脱奖励 |
| `wolf_alive_penalty` | 狼每步惩罚 | 鼓励狼尽快抓捕 | `-0.05` | 过大会导致冲撞 |
| `sheep_alive_reward` | 羊每步奖励 | 鼓励羊拖延生存 | `0.05` | 过大会只奖励拖延 |
| `wolf_crash_penalty` | 狼碰撞惩罚 | 狼撞墙/障碍惩罚，乘碰撞速度 | `-1.0` | 太小会不避障 |
| `sheep_crash_penalty` | 羊碰撞惩罚 | 羊撞墙/障碍惩罚，乘碰撞速度 | `-8.0` | 太大可能过度保守 |
| `wolf_distance_coef` | 狼距离奖励系数 | 奖励狼缩短归一化距离 | `16.0` | 过大可能忽略避障 |
| `wolf_near_distance_coef` | 狼近距奖励系数 | 近距离逼近的高阶奖励 | `12.0` | 影响抓捕终段 |
| `wolf_near_distance_range` | 狼近距范围 | 狼近距离塑形生效范围 | `80.0` | 与 `near_range` 对齐 |
| `wolf_near_distance_power` | 狼近距曲线幂次 | 控制近距离奖励曲线 | `2.0` | 越高越集中在近处 |
| `sheep_distance_coef` | 羊距离奖励系数 | 奖励羊拉开归一化距离 | `8.0` | 过大会只逃不避障 |
| `sheep_near_danger_coef` | 羊近险奖励系数 | 奖励羊降低近距离危险 | `10.0` | 影响近距离逃脱 |
| `sheep_near_danger_range` | 羊近险范围 | 羊近距离危险范围 | `80.0` | 与 `near_range` 对齐 |
| `sheep_near_danger_power` | 羊近险曲线幂次 | 控制危险曲线形状 | `2.0` | 越高越强调极近距离 |
| `sheep_clearance_coef` | 羊安全距离系数 | 奖励羊远离边界/障碍 | `2.0` | 过高会贴避障策略 |

## 8. 界面设计

### 8.1 主窗口布局

推荐布局：

```text
┌──────────────────────────────────────────────────────────────┐
│ 顶部状态栏：运行状态 / run_id / update / phase / sps / device │
├──────────────┬───────────────────────────────────────────────┤
│ 左侧导航      │ 当前页面                                      │
│ - 快速启动    │                                               │
│ - 训练规模    │                                               │
│ - 训练模式    │                                               │
│ - 自博弈      │                                               │
│ - PPO         │                                               │
│ - 模型        │                                               │
│ - 环境        │                                               │
│ - 观测        │                                               │
│ - 奖励        │                                               │
│ - 路径        │                                               │
│ - 实时监控    │                                               │
│ - 日志        │                                               │
│ - 运行历史    │                                               │
├──────────────┴───────────────────────────────────────────────┤
│ 底部操作栏：验证配置 / 复制命令 / 开始 / 优雅停止 / 强制停止  │
└──────────────────────────────────────────────────────────────┘
```

### 8.2 快速启动页

显示最少参数：

- 运行编号
- 设备
- 训练模式
- 更新轮数
- 环境数量
- 采样步数
- 对手来源
- checkpoint 输出目录

提供预设：

- 快速 smoke test
- CPU 调试
- GPU 标准训练
- 课程学习
- 自博弈稳定训练
- 固定 checkpoint 对战训练

### 8.3 奖励编辑页

奖励页应按语义分块：

- 终局奖励
- 每步奖励
- 碰撞惩罚
- 狼距离塑形
- 羊距离塑形
- 近距离危险塑形
- 障碍/边界安全

每个输入项显示：

- 中文名
- 当前值
- 默认值
- 简短解释
- 推荐范围
- 风险提示

支持操作：

- 恢复默认奖励
- 保存为奖励预设
- 加载奖励预设
- 对比两个奖励配置
- 一键生成“更强狼”“更强羊”“更保守避障”等预设

### 8.4 实时监控页

顶部指标卡片：

- `steps_per_sec`
- `update_seconds`
- `caught_rate_100`
- `timeout_rate_100`
- `wolf_return_mean_100`
- `sheep_return_mean_100`
- `wolf_approx_kl`
- `sheep_approx_kl`
- `wolf_grad_norm`
- `sheep_grad_norm`
- `wolf_skipped_minibatches`
- `sheep_skipped_minibatches`

图表分组：

| 分组 | 指标 |
| --- | --- |
| 性能 | `steps_per_sec`、`update_seconds` |
| 胜负 | `caught_rate_100`、`timeout_rate_100` |
| 碰撞 | `wolf_crash_rate_100`、`sheep_crash_rate_100`、`wolf_crash_speed_mean_100`、`sheep_crash_speed_mean_100` |
| 回报 | `wolf_return_mean_100`、`sheep_return_mean_100` |
| PPO Loss | `wolf_policy_loss`、`sheep_policy_loss`、`wolf_value_loss`、`sheep_value_loss` |
| 探索 | `wolf_entropy`、`sheep_entropy` |
| 稳定性 | `wolf_approx_kl`、`sheep_approx_kl`、`wolf_clip_fraction`、`sheep_clip_fraction`、`wolf_grad_norm`、`sheep_grad_norm` |
| 异常 | `wolf_skipped_minibatches`、`sheep_skipped_minibatches` |
| 对手来源 | `current_action_ratio`、`pool_action_ratio`、`rule_action_ratio`、`random_action_ratio`、`checkpoint_action_ratio` |

操作：

- 自动刷新开关
- 刷新间隔选择：0.5s / 1s / 2s / 5s
- 数据窗口：最近 100 / 500 / 2000 / 全部
- 导出图表
- 打开 `train.csv`

### 8.5 日志页

日志页功能：

- 实时 stdout/stderr。
- 过滤类型：全部、update、checkpoint、warning、error。
- 搜索文本。
- 复制选中。
- 清空显示。
- 打开日志目录。

### 8.6 运行历史页

扫描 `runs/*`，显示：

- run_id
- 开始时间
- 最后更新时间
- 最后 checkpoint
- 最终 caught / timeout
- 最终 return
- 配置 hash
- 是否存在异常 skipped minibatches

操作：

- 打开 run 目录。
- 加载该 run 的指标到图表。
- 复制该 run 的配置为新 run。
- 从最新 checkpoint 继续训练。

## 9. 实时图表设计

### 9.1 CSV 增量读取

不要每次完整读取 `train.csv`。推荐策略：

- `metrics_store.py` 记录当前文件路径、mtime、size、offset。
- 首次读取 header 和历史数据。
- 后续只读取新增字节。
- 如果文件变小，判定日志轮转或重写，重新读取。
- 内存默认保留最近 5000 行，用户可切换全部读取。

### 9.2 图表刷新策略

- 默认刷新间隔 1000ms。
- stdout 状态可以更频繁更新，但曲线不需要 100ms 刷新。
- 图表曲线只在 CSV 新增行时刷新。
- 使用 update index 或 global_step 作为 X 轴。

### 9.3 异常提示

当出现以下情况，状态栏应高亮：

- `wolf_skipped_minibatches > 0`
- `sheep_skipped_minibatches > 0`
- `approx_kl` 连续超过 `target_kl`
- `grad_norm` 持续贴近 `max_grad_norm`
- `steps_per_sec` 明显下降
- 训练进程非 0 退出

## 10. Checkpoint 兼容性检查

新版训练使用连续动作：

- `action_dim == 2`
- 观测默认 shape 为 `(35, 8)`

GUI 选择 checkpoint 时必须读取 checkpoint payload 或 sidecar metadata，检查：

- 文件是否存在。
- 是否能被 `torch.load(..., map_location="cpu")` 加载。
- `action_dim == 当前 action_dim`。
- `obs_shape == 当前 obs_shape`。
- checkpoint role 与选择位置匹配。
- `config_hash` 是否与当前配置一致。

处理策略：

- shape 或 action_dim 不一致：阻止启动。
- role 不匹配：强警告，默认阻止。
- config hash 不一致但 shape 兼容：允许启动，但提示“配置不同，可能影响训练稳定性”。

## 11. 参数校验规则

### 11.1 基础校验

- `updates > 0`
- `rollout_steps > 0`
- `num_envs > 0`
- `env_workers >= 0`
- `save_interval > 0`
- `log_interval > 0`
- `minibatch_size <= rollout_steps * num_envs`

### 11.2 PPO 校验

- `0 < gamma <= 1`
- `0 < gae_lambda <= 1`
- `clip_eps > 0`
- `entropy_coef >= 0`
- `value_coef >= 0`
- `value_clip_eps >= 0`
- `value_huber_beta >= 0`
- `max_grad_norm > 0`
- `target_kl >= 0`

### 11.3 模型校验

- `d_model > 0`
- `n_head > 0`
- `d_model % n_head == 0`
- `n_layer > 0`
- `ff_dim > 0`
- `0 <= dropout < 1`

### 11.4 自博弈校验

- mix ratios 全部 `>= 0`
- mix ratios 总和为 0 时提示会退回 current。
- source 为 `checkpoint` 或 mix checkpoint ratio 大于 0 时，对应 checkpoint 应存在。

### 11.5 环境和观测校验

- `width > 0`
- `height > 0`
- `max_episode_steps > 0`
- `wolf_max_speed > 0`
- `sheep_max_speed > 0`
- `wolf_radius > 0`
- `sheep_radius > 0`
- `obstacle_count >= 0`
- `obstacle_radius_min <= obstacle_radius_max`
- `min_spawn_distance > wolf_radius + sheep_radius`
- `ray_count > 0`
- `fov_sector_count > 0`
- `fov_samples_per_sector > 0`
- `sensor_range > 0`
- `near_range > 0`

### 11.6 奖励风险提示

这些不一定阻止启动，但应提示：

- 终局奖励绝对值远小于过程奖励累计值。
- `wolf_alive_penalty` 绝对值过大，可能导致狼冲撞。
- `sheep_alive_reward` 过大，可能让羊只追求拖延。
- `sheep_crash_penalty` 绝对值过大，可能导致羊过度保守。
- `wolf_distance_coef` 过大，可能让狼忽视避障。
- 近距离 range 与 `ObsConfig.near_range` 差异过大。

## 12. 参数 Schema 设计

推荐用 dataclass 定义 schema：

```python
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
```

schema 应用于：

- 自动生成表单控件。
- 自动生成中文 tooltip。
- 自动生成 CLI 命令。
- 自动保存 JSON 配置。
- 自动校验参数。
- 自动生成文档或帮助页。

## 13. 文件和入口迁移

迁移状态：

1. `wvs_ppo/gui_qt/` 已成为训练 GUI 实现。
2. `scripts/train_gui.py` 和 `scripts/train_gui_qt.py` 已指向 Qt GUI。
3. `scripts/train_cli.py` 保留 curses 终端训练面板。
4. 旧 Tkinter 训练 GUI 和 legacy 入口已移除。
5. README 更新新版 GUI 说明。

依赖更新：

```text
PySide6
pyqtgraph
```

可选依赖：

```text
orjson
```

如果希望保持基础训练安装轻量，可以考虑：

```toml
[project.optional-dependencies]
gui = ["PySide6", "pyqtgraph"]
```

## 14. 实施计划

### 阶段 1：后端参数契约

目标：

- 补齐 CLI 参数。
- 支持 JSON 配置。
- 支持 dry-run 配置校验。

交付：

- `train.py` 可从 CLI/JSON 构造完整 `EnvConfig`、`ObsConfig`、`RewardConfig`、`PPOConfig`、`ModelConfig`、`TrainConfig`。
- 每次训练写出 resolved config。
- CLI 参数测试通过。

### 阶段 2：参数 schema

目标：

- 建立唯一参数源。
- 补齐中文解释。

交付：

- `param_schema.py`
- `config_model.py`
- `command_builder.py`
- schema 覆盖测试。

### 阶段 3：Qt 主框架

目标：

- 新 GUI 可以打开、编辑参数、生成命令、启动训练、停止训练、显示日志。

交付：

- `main_window.py`
- `process_manager.py`
- 基本表单和日志视图。

### 阶段 4：实时图表

目标：

- 替换 Tkinter Canvas 图表。
- 支持分组实时曲线。

交付：

- `metrics_store.py`
- `charts.py`
- 指标卡片。

### 阶段 5：奖励编辑器

目标：

- 支持完整奖励配置和预设。

交付：

- `reward_editor.py`
- 奖励风险提示。
- 奖励预设保存/加载。

### 阶段 6：运行历史和 checkpoint 检查

目标：

- 支持 run 历史、配置复现、checkpoint 兼容性检查。

交付：

- `run_store.py`
- `checkpoint_inspector.py`
- 历史 run 页面。

### 阶段 7：入口切换和文档

目标：

- 新版 GUI 成为默认入口。
- 只保留 Qt GUI 和 CLI GUI 两套训练控制台。

交付：

- `scripts/train_gui.py` 指向新版。
- `scripts/train_cli.py` 保留终端面板。
- README 更新。

## 15. 测试计划

### 15.1 单元测试

- schema 覆盖全部 Config 字段。
- schema 覆盖全部 CLI 参数。
- 每个参数都有中文名称和中文说明。
- 命令生成结果能被 `argparse` 解析。
- JSON 配置保存和加载前后一致。
- CSV 增量读取能处理新增行、空文件、日志轮转。
- checkpoint inspector 能识别兼容和不兼容 checkpoint。

### 15.2 集成测试

快速训练命令：

```bash
python scripts/train_ppo.py --updates 1 --rollout-steps 32 --num-envs 2 --ppo-epochs 1 --minibatch-size 16
```

GUI smoke test：

- 打开新版 GUI。
- 加载 smoke test 预设。
- 点击验证配置。
- 点击开始训练。
- 确认日志滚动。
- 确认图表出现数据。
- 点击优雅停止。
- 确认 checkpoint 和 resolved config 写出。

### 15.3 回归测试

- 原有 `scripts/train_ppo.py` 训练命令不破坏。
- 原有 `scripts/game_gui.py` 不受影响。
- 原有 checkpoint 加载逻辑不破坏，只在 GUI 层增加校验。

## 16. 验收标准

完整改版完成后应满足：

- GUI 覆盖全部训练参数。
- GUI 支持完整奖励配置。
- 所有参数有中文说明。
- 支持参数分类和高级参数折叠。
- 支持配置保存、加载、复制命令、运行历史。
- 支持实时图表并覆盖关键指标。
- 支持 checkpoint 兼容性校验。
- 支持优雅停止和强制停止。
- 新版 GUI 不因长时间训练或大 CSV 明显卡顿。
- 不再存在旧 Tkinter 训练 GUI 或 legacy 入口。

## 17. 风险与对策

| 风险 | 影响 | 对策 |
| --- | --- | --- |
| PySide6 依赖较大 | 安装包变重 | 作为 optional dependency；旧 CLI 不依赖 GUI |
| 参数太多导致 UI 复杂 | 用户难用 | 快速启动页 + 高级页折叠 + 预设 |
| 奖励配置过度自由 | 训练不稳定 | 风险提示、默认预设、dry-run 校验 |
| checkpoint 不兼容 | 训练启动后崩溃 | GUI 启动前强校验 |
| CSV 持续增长 | 图表卡顿 | 增量读取 + 最近 N 行窗口 |
| CLI/GUI 再次漂移 | 功能缺失 | schema 作为唯一参数源，测试强制覆盖 |

## 18. 推荐的最小落地顺序

如果要尽快开始实施，建议按以下顺序：

1. 补齐 `train.py` 的 CLI 和 JSON 配置入口。
2. 新增 `param_schema.py`，先覆盖现有 CLI 和 Config。
3. 新增 PySide6 GUI 壳，只实现参数页、命令预览、启动/停止、日志。
4. 接入 pyqtgraph 实时图表。
5. 做奖励编辑器和 checkpoint 检查。
6. 做运行历史和配置复现。

这样可以保证每一步都可运行、可回退，不会一次性替换导致训练入口不可用。
