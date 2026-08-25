# Model Card: Wolf vs Sheep PPO v0.1.0

## Overview

This release contains two PPO policy checkpoints for the continuous-action
wolf-vs-sheep environment. The policies use the project's default Transformer
actor-critic configuration and the current `35 x 8` token observation schema.

## Checkpoints

| Role | File | SHA-256 |
| --- | --- | --- |
| Wolf | [wolf_ppo_update_000129.pt](https://github.com/klpzj/wolf-vs-sheep-ppo/releases/download/v0.1.0/wolf_ppo_update_000129.pt) | `4b1d158c8b5554ea471a9088d39a41b97e0f4faa04258fb2d422ee885ce03ac4` |
| Sheep | [sheep_ppo_update_000129.pt](https://github.com/klpzj/wolf-vs-sheep-ppo/releases/download/v0.1.0/sheep_ppo_update_000129.pt) | `42311188c5126d6ad7f5fbf9ec17b8354f3a6c29131907520cee1944aabe9f53` |

Both checkpoints were saved at update 129 and load with observation shape
`(35, 8)`. They are compatible with the continuous two-dimensional action
space used by v0.1.0, not older discrete-action checkpoints.

## Training Data

The policies were produced through self-play in the synthetic simulator in this
repository. They do not depend on an external image, text, personal, or
real-world sensor dataset.

## Loading

```python
from wvs_ppo.rl import PPOAgent

wolf = PPOAgent.from_checkpoint(
    "wolf_ppo_update_000129.pt", device="cpu", load_optimizer=False
)
sheep = PPOAgent.from_checkpoint(
    "sheep_ppo_update_000129.pt", device="cpu", load_optimizer=False
)
```

```bash
python scripts/eval_ppo.py --wolf wolf_ppo_update_000129.pt --sheep sheep_ppo_update_000129.pt --episodes 100
python scripts/play_game.py --mode ai-vs-ai --wolf wolf_ppo_update_000129.pt --sheep sheep_ppo_update_000129.pt
```

## Intended Use

- Reproducing and evaluating the v0.1.0 environment behavior.
- Demonstrating PPO self-play and multi-agent continuous control.
- Serving as initialization or opponents for further experiments.
- Testing the Python and native C++ environment backends.

## Limitations

- These are research and demonstration artifacts, not safety-critical systems.
- Performance depends on the exact v0.1.0 environment and model configuration.
- Update 129 is intermediate and is not claimed to be optimal or robust.
- PyTorch checkpoints use Python serialization. Load trusted files only and
  verify their SHA-256 digest first.

## License

The code and published checkpoints are licensed under the [MIT License](LICENSE).
