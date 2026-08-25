# Wolf vs Sheep PPO

[![测试](https://github.com/klpzj/wolf-vs-sheep-ppo/actions/workflows/tests.yml/badge.svg)](https://github.com/klpzj/wolf-vs-sheep-ppo/actions/workflows/tests.yml)

[English](README.md) | **简体中文**

Wolf vs Sheep PPO 是一个独立的多智能体强化学习项目，使用 Transformer/MLP 策略、PPO 和自博弈训练实现狼羊追逐环境。

项目包含环境、Token 观测、连续动作空间、奖励塑形、训练器、checkpoint 格式、评估工具、原生 C++ 批量后端，以及 Pygame、Qt、终端和浏览器界面。

## 主要特性

- 狼和羊均使用单位圆内的二维连续加速度动作 `[ax, ay]`。
- 默认观测为 `35 x 8` Token：自身状态、对手相对状态、时间信息、16 条传感器射线和 16 个视野占用扇区。
- 支持 Transformer 与 MLP actor-critic 策略。
- 支持双边、交替、单角色、胜率切换和课程学习等训练模式。
- 对手可使用当前策略、规则、随机、固定 checkpoint、checkpoint 池或混合采样。
- 提供 Python 参考环境和 pybind11/C++ 原生批量环境，并有物理、奖励和观测一致性测试。
- 提供 Pygame、Qt、终端面板、WebUI 和 Gymnasium 接口。

当前连续动作和观测格式与早期离散动作 checkpoint 不兼容。旧实验应保留在独立运行目录，新版本请开始新的训练运行。

## 安装

需要 Python 3.9 或更高版本。CI 持续测试 Python 3.10、3.11 和 3.12。

```bash
git clone https://github.com/klpzj/wolf-vs-sheep-ppo.git
cd wolf-vs-sheep-ppo
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

按需安装可选界面：

```bash
python -m pip install -e '.[gui]'  # Qt 训练控制台
python -m pip install -e '.[gym]'  # Gymnasium 包装器
python -m pip install -e '.[web]'  # 浏览器游戏服务
python -m pip install -e '.[dev]'  # 测试依赖
```

## 开源预训练权重

`v0.1.0` 提供两个采用 MIT 许可证的 PPO checkpoint，作为 GitHub Release 附件公开下载：

| 角色 | 文件 | SHA-256 |
| --- | --- | --- |
| 狼 | [wolf_ppo_update_000129.pt](https://github.com/klpzj/wolf-vs-sheep-ppo/releases/download/v0.1.0/wolf_ppo_update_000129.pt) | `4b1d158c8b5554ea471a9088d39a41b97e0f4faa04258fb2d422ee885ce03ac4` |
| 羊 | [sheep_ppo_update_000129.pt](https://github.com/klpzj/wolf-vs-sheep-ppo/releases/download/v0.1.0/sheep_ppo_update_000129.pt) | `42311188c5126d6ad7f5fbf9ec17b8354f3a6c29131907520cee1944aabe9f53` |

下载并校验：

```bash
curl -LO https://github.com/klpzj/wolf-vs-sheep-ppo/releases/download/v0.1.0/wolf_ppo_update_000129.pt
curl -LO https://github.com/klpzj/wolf-vs-sheep-ppo/releases/download/v0.1.0/sheep_ppo_update_000129.pt
sha256sum wolf_ppo_update_000129.pt sheep_ppo_update_000129.pt
```

权重架构、训练来源、用途和限制见 [MODEL_CARD.md](MODEL_CARD.md)。PyTorch checkpoint 使用 Python 序列化机制，请只加载可信来源并先核对 SHA-256。

## 快速冒烟测试

```bash
python scripts/train_ppo.py --updates 1 --rollout-steps 32 --num-envs 2 --ppo-epochs 1 --minibatch-size 16
```

每次训练默认写入独立的 `runs/<run_id>/`，其中包含 checkpoint、日志和解析后的配置。可使用 `--run-id my_run` 固定运行名。

## 训练

基本训练：

```bash
python scripts/train_ppo.py --updates 1000 --num-envs 8 --rollout-steps 256 --mode alternate
```

多进程环境步进：

```bash
python scripts/train_ppo.py --num-envs 16 --env-workers 8 --rollout-steps 256
```

`--env-workers 0` 表示自动选择，`--env-workers 1` 强制串行执行，便于调试。

训练模式：

- `both`：同一批自博弈 rollout 同时更新狼和羊。
- `alternate`：按 `--switch-interval` 交替更新角色。
- `wolf`：只训练狼。
- `sheep`：只训练羊。
- `win_rate_switch`：根据捕获率和超时率切换角色。
- `curriculum`：分别预热狼和羊，再进入交替自博弈。

例如，让狼对抗规则羊：

```bash
python scripts/train_ppo.py --mode wolf --sheep-opponent-source rule
```

配置可从 JSON 读取，也可只解析而不启动训练：

```bash
python scripts/train_ppo.py --config-json run_config.json --dry-run-config
python scripts/train_ppo.py --dump-effective-config runs/example/resolved_config.json
```

## 原生 C++ 后端

默认后端是 Python 参考实现。高吞吐训练可构建 pybind11/CMake 扩展并选择 C++ 批量后端：

```bash
python -m pip install -e . --no-build-isolation
python scripts/train_ppo.py --env-backend cpp --native-env-threads 1 --num-envs 64 --rollout-steps 128 --device cuda
```

`--env-backend native` 是 `cpp` 的别名。比较 Python 和 C++ 后端：

```bash
python scripts/benchmark_env_backends.py --device cuda --num-envs 64 --rollout-steps 128 --updates 4 --warmup-updates 1 --run-root /tmp/wvs_backend_benchmark
```

Release 还提供 CPython 3.10、Linux x86_64 的原生 wheel。

## 训练界面

Qt 控制台：

```bash
python -m pip install -e '.[gui]'
python scripts/train_gui.py
```

Qt 界面支持参数编辑、配置保存/加载、实时日志、指标图表、checkpoint 兼容性检查、运行历史和优雅停止。

无 X11 转发的 SSH 会话可使用终端训练面板：

```bash
python scripts/train_cli.py
```

## 评估和游戏

评估公开权重：

```bash
python scripts/eval_ppo.py --wolf wolf_ppo_update_000129.pt --sheep-source rule --episodes 100
```

观看两个公开权重对战：

```bash
python scripts/play_game.py --mode ai-vs-ai --wolf wolf_ppo_update_000129.pt --sheep sheep_ppo_update_000129.pt
```

加载手工地图：

```bash
python scripts/play_game.py --map-json maps/example_manual_map.json --mode human-wolf --sheep-source rule
```

地图 JSON 支持宽高、可选出生点和圆形障碍物：

```json
{
  "width": 140,
  "height": 100,
  "wolf_spawn": [20, 50],
  "sheep_spawn": [120, 50],
  "obstacles": [{"x": 70, "y": 50, "radius": 12}]
}
```

## 游戏 GUI

```bash
python scripts/game_gui.py
```

启动器可选择人类/AI 模式、checkpoint/规则/随机策略、地图和渲染选项。游戏中狼使用方向键，羊使用 `W/A/S/D`，`Space` 暂停，`R` 重置，`Y` 切换射线，`T` 切换轨迹，`Esc` 退出。

## 游戏 WebUI

```bash
python -m pip install -e '.[web]'
python scripts/game_webui.py --host 127.0.0.1 --port 8765
```

浏览器打开 `http://127.0.0.1:8765`。游戏逻辑、checkpoint 推理和后端选择在服务器运行，浏览器负责 Canvas 渲染和键盘输入。

## Gymnasium

```python
import gymnasium as gym
from wvs_ppo.env import register_gym_envs

register_gym_envs()
env = gym.make("WolfVsSheepWolf-v0", opponent_source="rule", backend="cpp")
obs, info = env.reset(seed=123)
```

可用 ID 为 `WolfVsSheepWolf-v0`、`WolfVsSheepSheep-v0` 和作为狼角色别名的 `WolfVsSheep-v0`。

## 测试与构建

```bash
python -m unittest discover -s tests
python -m build --wheel --no-isolation
```

CI 会在 Python 3.10、3.11 和 3.12 上运行完整测试、构建 native wheel，并检查 wheel 不包含构建机绝对 RPATH。

## 仓库结构

- `wvs_ppo/`：环境、策略、训练器和用户界面。
- `cpp/`：原生 C++ 批量环境后端。
- `scripts/`：训练、评估、游戏、GUI、WebUI 和 benchmark 入口。
- `tests/`：Python、C++ 一致性、GUI 核心和 WebUI 测试。
- `maps/`、`presets/`：示例地图和奖励预设。
- `docs/`：架构与界面设计文档。

版本历史见 [CHANGELOG.md](CHANGELOG.md)，C++ 后端设计见 [docs/GYM_CPP_BACKEND_PLAN.md](docs/GYM_CPP_BACKEND_PLAN.md)。

## 许可证

代码和公开发布的 PPO checkpoint 统一使用 [MIT License](LICENSE)。允许使用、复制、修改、合并、发布、分发、再许可和销售，但不提供任何形式的担保。
