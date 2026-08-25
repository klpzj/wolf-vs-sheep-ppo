# Wolf vs Sheep PPO

[![Tests](https://github.com/klpzj/wolf-vs-sheep-ppo/actions/workflows/tests.yml/badge.svg)](https://github.com/klpzj/wolf-vs-sheep-ppo/actions/workflows/tests.yml)

**English** | [简体中文](README_zh-CN.md)

A standalone Transformer + PPO rewrite of the wolf-vs-sheep project.

The original `wolf_vs_sheep` directory is not modified. This project has its own
multi-agent environment, token observations, Transformer actor-critic policy,
PPO trainer, checkpoint format, evaluator, and Pygame viewer.

## Installation

Python 3.9 or newer is required. The CI matrix tests Python 3.10 through 3.12.

```bash
git clone https://github.com/klpzj/wolf-vs-sheep-ppo.git
cd wolf-vs-sheep-ppo
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Install optional interfaces as needed:

```bash
python -m pip install -e '.[gui]'  # Qt training console
python -m pip install -e '.[gym]'  # Gymnasium wrappers
python -m pip install -e '.[web]'  # Browser game server
python -m pip install -e '.[dev]'  # Test dependencies
```

## Pretrained Checkpoints

The MIT-licensed v0.1.0 PPO checkpoints are published as GitHub release assets:

| Role | File | SHA-256 |
| --- | --- | --- |
| Wolf | [wolf_ppo_update_000129.pt](https://github.com/klpzj/wolf-vs-sheep-ppo/releases/download/v0.1.0/wolf_ppo_update_000129.pt) | `4b1d158c8b5554ea471a9088d39a41b97e0f4faa04258fb2d422ee885ce03ac4` |
| Sheep | [sheep_ppo_update_000129.pt](https://github.com/klpzj/wolf-vs-sheep-ppo/releases/download/v0.1.0/sheep_ppo_update_000129.pt) | `42311188c5126d6ad7f5fbf9ec17b8354f3a6c29131907520cee1944aabe9f53` |

Verify downloads before loading them:

```bash
sha256sum wolf_ppo_update_000129.pt sheep_ppo_update_000129.pt
```

Code and published checkpoints use the [MIT License](LICENSE). See
[MODEL_CARD.md](MODEL_CARD.md) for architecture, intended use, and limitations.

Current action/observation schema:

- Actions are continuous 2D acceleration vectors `[ax, ay]` in the unit disk.
  Pygame keyboard control still uses arrow keys / `WASD`, including normalized
  diagonals.
- Observations are `35 x 8` token tensors: self state, opponent relative state,
  elapsed/remaining/limit time, 16 sensor rays, and 16 FOV occupancy sectors.
- Speed normalization uses fixed capability scales (`agent=10`,
  `relative=20`) plus local task scales (`near_range`, `sensor_range`,
  `catch_radius`), not raw arena width/height.
- Obstacles and boundaries are only exposed through perception tokens; agents do
  not receive obstacle centers/radii or exact boundary-distance fields.
- Wolf and sheep both use near-range high-order potential shaping: wolf is
  rewarded for closing inside the near band, while sheep is rewarded for
  reducing near-danger inside that same band.
- A configurable wall-stick penalty discourages policies from staying against
  arena boundaries: tune `--wolf-wall-stick-penalty`,
  `--sheep-wall-stick-penalty`, `--wall-stick-penalty-range`, and
  `--wall-stick-penalty-power`.

## Repository Layout

- `wvs_ppo/`: Python environments, policies, trainers, and user interfaces.
- `cpp/`: pybind11 native batched environment backend.
- `scripts/`: training, evaluation, play, GUI, WebUI, and benchmark entry points.
- `tests/`: Python, native-backend parity, GUI-core, and WebUI tests.
- `maps/` and `presets/`: checked-in examples for maps and reward settings.
- `docs/`: architecture and interface design notes.

See [CHANGELOG.md](CHANGELOG.md) for release history. Native-backend design and
validation details are in [docs/GYM_CPP_BACKEND_PLAN.md](docs/GYM_CPP_BACKEND_PLAN.md).

This schema is not compatible with older discrete-action checkpoints. Start a
new run directory after this change.

## Quick Smoke Test

```bash
python scripts/train_ppo.py --updates 1 --rollout-steps 32 --num-envs 2 --ppo-epochs 1 --minibatch-size 16
```

## Train

```bash
python scripts/train_ppo.py --updates 1000 --num-envs 8 --rollout-steps 256 --mode alternate
```

By default each training launch writes to an isolated `runs/<run_id>/` folder
containing its own `checkpoints/` and `logs/`. Use `--run-id my_run` for a
stable name, or `--no-run-dir` to write directly to `--checkpoint-dir` and
`--log-dir`.

`--num-envs` is the total number of environments. `--env-workers` controls real
parallel environment worker processes:

```bash
python scripts/train_ppo.py --num-envs 16 --env-workers 8 --rollout-steps 256
```

Use `--env-workers 0` for auto selection, or `--env-workers 1` to force serial
stepping for debugging.

### Native C++ Environment Backend

The default backend is the pure Python reference environment. For higher
throughput training, build the pybind11/CMake extension and select the native
batched backend:

```bash
python -m pip install -e . --no-build-isolation
python scripts/train_ppo.py --env-backend cpp --native-env-threads 1 --num-envs 64 --rollout-steps 128 --device cuda
```

`--env-backend native` is accepted as an alias for `cpp`. The C++ backend keeps
the same observation and reward semantics as the Python backend, but uses a
batched API in the trainer to avoid per-env Gym-style Python stepping overhead.

Benchmark Python versus C++ backends with identical training parameters:

```bash
python scripts/benchmark_env_backends.py --device cuda --num-envs 64 --rollout-steps 128 --updates 4 --warmup-updates 1 --run-root /tmp/wvs_backend_benchmark
```

Use the generated summary CSV and `logs/train.csv` timing columns to decide the
next optimization target. In current medium CUDA measurements, C++ env stepping
is no longer the dominant cost; policy/opponent-policy time is the next area to
profile.

Full configs can also be loaded or inspected without starting training:

```bash
python scripts/train_ppo.py --config-json run_config.json --dry-run-config
python scripts/train_ppo.py --dump-effective-config runs/example/resolved_config.json
```

Opponent sources can be selected independently from the trained role:

```text
current      use the in-memory neural policy
rule         use heuristic chase/flee policy
random       use random actions
checkpoint   use a fixed checkpoint
pool         sample from saved checkpoints
mix          sample current/pool/rule/random/checkpoint by ratios
```

Example: train wolf against a heuristic sheep:

```bash
python scripts/train_ppo.py --mode wolf --sheep-opponent-source rule
```

Example: alternating self-play with rule/random/current mix:

```bash
python scripts/train_ppo.py --mode alternate --wolf-opponent-source mix --sheep-opponent-source mix
```

Default policy size is the medium Transformer profile:

```text
d_model=320, n_head=8, n_layer=4, ff_dim=768, dropout=0.0
```

Override it from CLI when needed:

```bash
python scripts/train_ppo.py --d-model 384 --n-head 8 --n-layer 6 --ff-dim 1536
```

## Training GUI

```bash
pip install -e .[gui]
python scripts/train_gui.py
```

The default training GUI is the Qt control console. It can configure all training
parameters, save/load configs, launch training, show filtered live logs, monitor
CSV metrics, inspect checkpoint compatibility, browse run history, and request a
graceful stop after the current PPO update.

```bash
python scripts/train_gui_qt.py
```

For SSH sessions without X11 forwarding, use the terminal training panel:

```bash
python scripts/train_cli.py
```

It supports grouped parameter editing, training/reward presets, config
validation, checkpoint checks, config save/load, live logs, training launch,
graceful stop (`g`), and force stop (`x`) from a curses UI.
Press Enter on a text field and paste normally to insert paths or numeric
values. Press `c` to copy the full training command through OSC 52 terminal
clipboard support, or `y` to copy the selected parameter value.

Modes:

- `both`: update wolf and sheep from the same self-play rollout.
- `alternate`: alternate the trained role every `--switch-interval` updates.
- `wolf`: train only wolf.
- `sheep`: train only sheep.
- `win_rate_switch`: switch trained role by caught/timeout rates.
- `curriculum`: warm up wolf, warm up sheep, then alternate self-play.

## Evaluate

```bash
python scripts/eval_ppo.py --wolf checkpoints/wolf/wolf_ppo_update_000100.pt --sheep-source rule --episodes 100
```

## Play / Watch

```bash
python scripts/play_game.py --mode ai-vs-ai --wolf checkpoints/wolf/wolf_ppo_update_000050.pt --sheep checkpoints/sheep/sheep_ppo_update_000050.pt
```

The play command can use a manually-authored map JSON:

```bash
python scripts/play_game.py --map-json maps/example_manual_map.json --mode human-wolf --sheep-source rule
```

Map JSON accepts `width`, `height`, optional `wolf_spawn` / `sheep_spawn`
points, and fixed circular `obstacles`:

```json
{
  "width": 140,
  "height": 100,
  "wolf_spawn": [20, 50],
  "sheep_spawn": [120, 50],
  "obstacles": [{"x": 70, "y": 50, "radius": 12}]
}
```

Without a JSON file, you can still set the play map from CLI, for example
`--env-width 180 --env-height 120 --obstacles 4`.

## Game GUI

```bash
python scripts/game_gui.py
```

The launcher lets you choose human/AI mode, choose checkpoint/rule/random
sources, pick wolf and sheep checkpoints, manually set map size/random
obstacles or load a map JSON, toggle sensor rays/trails, and start the Pygame
arena. In game: wolf uses arrow keys, sheep uses `W/A/S/D`, `Space` pauses,
`R` resets, `+/-` changes FPS, `Y` toggles rays, `T` toggles trails, `H`
toggles help, and `Esc` quits.

Keyboard movement only controls roles set to a human mode. `AI vs AI` ignores
wolf/sheep movement keys and only keeps the global hotkeys active.

## Game WebUI

```bash
pip install -e .[web]
python scripts/game_webui.py --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` in a browser. The WebUI runs the game logic,
checkpoint inference, rule/random policies, and Python/C++ backend selection on
the server, while the browser handles Canvas rendering and keyboard input.
Wolf uses arrow keys, sheep uses `W/A/S/D`, `Space` pauses, and `R` resets.

## Gymnasium

The high-throughput PPO trainer uses the batched backend directly. For
Gymnasium tools, register the single-agent wrappers:

```python
import gymnasium as gym
from wvs_ppo.env import register_gym_envs

register_gym_envs()
env = gym.make("WolfVsSheepWolf-v0", opponent_source="rule", backend="cpp")
obs, info = env.reset(seed=123)
```

Available IDs are `WolfVsSheepWolf-v0`, `WolfVsSheepSheep-v0`, and
`WolfVsSheep-v0` as a wolf-role alias. Each wrapper controls one role and uses
`rule`, `random`, or `zero` for the opponent policy.

## License

The code and published PPO checkpoints are licensed under the [MIT License](LICENSE).
