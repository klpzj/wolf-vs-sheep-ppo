# Changelog

All notable changes to this project are documented in this file.

## [0.1.0] - 2026-08-25

### Added

- Multi-agent wolf-vs-sheep environment with configurable maps, observations,
  physics, and reward shaping.
- Transformer and MLP actor-critic policies with PPO self-play training.
- Python and native C++ batched environment backends with parity tests.
- Pygame, Qt, terminal, and browser interfaces for training and play.
- Gymnasium wrappers for single-agent integrations.
- Benchmark tooling, example maps, reward presets, and GitHub Actions tests.

### Fixed

- Removed build-environment RPATH entries from native wheels so artifacts do
  not depend on the build machine's Conda installation path.

### Release Assets

- `wolf_ppo_update_000129.pt`: wolf policy checkpoint at update 129.
- `sheep_ppo_update_000129.pt`: sheep policy checkpoint at update 129.
- Platform-specific native wheel built for CPython 3.10 on Linux x86_64.

[0.1.0]: https://github.com/klpzj/wolf-vs-sheep-ppo/releases/tag/v0.1.0
