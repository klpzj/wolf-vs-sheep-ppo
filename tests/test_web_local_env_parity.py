from __future__ import annotations

import json
import subprocess
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from wvs_ppo.config import EnvConfig, ObsConfig, RewardConfig
from wvs_ppo.env import WolfVsSheepPPOEnv
from wvs_ppo.env.entities import Entity


ROOT = Path(__file__).resolve().parents[1]
LOCAL_ENV_JS = ROOT / "wvs_ppo" / "web_game" / "static" / "local_env.js"


def _set_python_state(env: WolfVsSheepPPOEnv, state: dict[str, Any]) -> None:
    assert env.world.wolf is not None
    assert env.world.sheep is not None
    env.world.wolf.pos = np.asarray(state["wolf_pos"], dtype=np.float32)
    env.world.wolf.vel = np.asarray(state["wolf_vel"], dtype=np.float32)
    env.world.sheep.pos = np.asarray(state["sheep_pos"], dtype=np.float32)
    env.world.sheep.vel = np.asarray(state["sheep_vel"], dtype=np.float32)
    env.world.step_count = int(state.get("step_count", 0))
    env.world.obstacles = [
        Entity.create(
            float(obstacle["x"]),
            float(obstacle["y"]),
            float(obstacle["radius"]),
            0.0,
            (135, 135, 135),
            f"obstacle_{idx}",
        )
        for idx, obstacle in enumerate(state.get("obstacles", []))
    ]


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    return value


def _run_js_case(payload: dict[str, Any]) -> dict[str, Any]:
    script = r"""
const fs = require("fs");
global.window = global;
require(process.argv[1]);
const payload = JSON.parse(fs.readFileSync(0, "utf8"));
const env = new global.WvsLocalEnv({
  mode: "human-vs-human",
  wolf_source: "random",
  sheep_source: "random",
  fps: 60,
  show_rays: true,
  show_trails: true,
  seed: payload.seed ?? 7,
  env_config: payload.env_config,
  obs_config: payload.obs_config,
  reward_config: payload.reward_config,
});
if (payload.state) env.setState(payload.state);
let result = {};
if (payload.action) {
  env.advance({ wolf: payload.action.wolf, sheep: payload.action.sheep });
}
result.state = env.getState();
result.snapshot = env.snapshot();
result.wolf_obs = Array.from(env.buildObservation("wolf"));
result.sheep_obs = Array.from(env.buildObservation("sheep"));
process.stdout.write(JSON.stringify(result));
"""
    proc = subprocess.run(
        ["node", "-e", script, str(LOCAL_ENV_JS)],
        input=json.dumps(payload),
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return json.loads(proc.stdout)


class WebLocalEnvParityTests(unittest.TestCase):
    def assert_transition_matches(
        self,
        env_cfg: EnvConfig,
        obs_cfg: ObsConfig,
        reward_cfg: RewardConfig,
        state: dict[str, Any],
        wolf_action: Any,
        sheep_action: Any,
        *,
        atol: float = 1e-5,
    ) -> None:
        py_env = WolfVsSheepPPOEnv(env_cfg, reward_cfg, obs_cfg, seed=7)
        py_env.reset(seed=7)
        _set_python_state(py_env, state)
        py_obs, py_rewards, py_done, py_info = py_env.step({"wolf": wolf_action, "sheep": sheep_action})
        assert py_env.world.wolf is not None
        assert py_env.world.sheep is not None

        js = _run_js_case(
            {
                "seed": 7,
                "env_config": asdict(env_cfg),
                "obs_config": asdict(obs_cfg),
                "reward_config": asdict(reward_cfg),
                "state": state,
                "action": {"wolf": wolf_action, "sheep": sheep_action},
            }
        )
        js_state = js["state"]
        js_stats = js["snapshot"]["stats"]
        js_info = js["snapshot"]["config"]

        np.testing.assert_allclose(js_state["wolf_pos"], py_env.world.wolf.pos, rtol=1e-6, atol=atol)
        np.testing.assert_allclose(js_state["wolf_vel"], py_env.world.wolf.vel, rtol=1e-6, atol=atol)
        np.testing.assert_allclose(js_state["sheep_pos"], py_env.world.sheep.pos, rtol=1e-6, atol=atol)
        np.testing.assert_allclose(js_state["sheep_vel"], py_env.world.sheep.vel, rtol=1e-6, atol=atol)
        self.assertEqual(js_state["step_count"], py_env.world.step_count)
        self.assertEqual(js_info["obs_config"]["token_count"], obs_cfg.token_count)

        self.assertEqual(bool(py_done), str(js_stats["last_result"]) in {"caught", "timeout"})
        self.assertEqual(str(js_stats["last_result"]), str(py_info["result"]) if py_done else "ready")
        self.assertAlmostEqual(float(js_stats["wolf_return"]), float(py_rewards["wolf"]), delta=1e-5)
        self.assertAlmostEqual(float(js_stats["sheep_return"]), float(py_rewards["sheep"]), delta=1e-5)
        self.assertAlmostEqual(float(js_stats["distance"]), float(py_info["distance"]), delta=1e-5)

        np.testing.assert_allclose(
            np.asarray(js["wolf_obs"], dtype=np.float32).reshape(obs_cfg.token_count, obs_cfg.token_feature_dim),
            py_obs["wolf"],
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(js["sheep_obs"], dtype=np.float32).reshape(obs_cfg.token_count, obs_cfg.token_feature_dim),
            py_obs["sheep"],
            rtol=1e-5,
            atol=1e-5,
        )

    def test_small_schema_transition_with_obstacle(self) -> None:
        self.assert_transition_matches(
            EnvConfig(width=100, height=100, max_episode_steps=500, obstacle_count=0, min_spawn_distance=10),
            ObsConfig(ray_count=4, fov_sector_count=4, fov_samples_per_sector=3),
            RewardConfig(),
            {
                "wolf_pos": [25.0, 50.0],
                "wolf_vel": [3.0, -1.0],
                "sheep_pos": [72.0, 54.0],
                "sheep_vel": [-2.0, 1.5],
                "step_count": 249,
                "obstacles": [{"x": 50.0, "y": 50.0, "radius": 5.0}],
            },
            [0.9, 0.9],
            [-0.5, 0.25],
        )

    def test_wall_collision_transition(self) -> None:
        self.assert_transition_matches(
            EnvConfig(width=100, height=100, max_episode_steps=50, obstacle_count=0, min_spawn_distance=10),
            ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2),
            RewardConfig(),
            {
                "wolf_pos": [6.0, 50.0],
                "wolf_vel": [-5.0, 0.0],
                "sheep_pos": [80.0, 50.0],
                "sheep_vel": [0.0, 0.0],
            },
            [0.0, 0.0],
            [0.0, 0.0],
        )

    def test_wall_bounce_transition(self) -> None:
        self.assert_transition_matches(
            EnvConfig(
                width=100,
                height=100,
                max_episode_steps=50,
                obstacle_count=0,
                min_spawn_distance=10,
                natural_speed_decay=0.0,
                collision_bounce=1.0,
            ),
            ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2),
            RewardConfig(),
            {
                "wolf_pos": [6.0, 50.0],
                "wolf_vel": [-5.0, 0.0],
                "sheep_pos": [80.0, 50.0],
                "sheep_vel": [0.0, 0.0],
            },
            [0.0, 0.0],
            [0.0, 0.0],
        )

    def test_obstacle_bounce_transition(self) -> None:
        self.assert_transition_matches(
            EnvConfig(
                width=100,
                height=100,
                max_episode_steps=50,
                obstacle_count=0,
                min_spawn_distance=10,
                natural_speed_decay=0.0,
                collision_bounce=1.0,
            ),
            ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2),
            RewardConfig(),
            {
                "wolf_pos": [45.0, 50.0],
                "wolf_vel": [5.0, 0.0],
                "sheep_pos": [85.0, 50.0],
                "sheep_vel": [0.0, 0.0],
                "obstacles": [{"x": 55.0, "y": 50.0, "radius": 5.0}],
            },
            [0.0, 0.0],
            [0.0, 0.0],
        )

    def test_action_clamp_and_speed_cap(self) -> None:
        self.assert_transition_matches(
            EnvConfig(
                width=100,
                height=100,
                max_episode_steps=50,
                obstacle_count=0,
                min_spawn_distance=10,
                wolf_max_accel=1.0,
                sheep_max_accel=1.0,
                wolf_max_speed=10.0,
            ),
            ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2),
            RewardConfig(),
            {
                "wolf_pos": [20.0, 50.0],
                "wolf_vel": [20.0, 0.0],
                "sheep_pos": [80.0, 50.0],
                "sheep_vel": [0.0, 0.0],
            },
            [3.0, 4.0],
            [0.0, 0.0],
        )

    def test_swept_catch_transition(self) -> None:
        self.assert_transition_matches(
            EnvConfig(
                width=100,
                height=100,
                max_episode_steps=50,
                obstacle_count=0,
                min_spawn_distance=10,
                wolf_radius=2.0,
                sheep_radius=2.0,
                natural_speed_decay=0.0,
                wolf_max_speed=100.0,
                sheep_max_speed=100.0,
            ),
            ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2),
            RewardConfig(),
            {
                "wolf_pos": [20.0, 48.5],
                "wolf_vel": [40.0, 0.0],
                "sheep_pos": [80.0, 51.5],
                "sheep_vel": [-40.0, 0.0],
            },
            [0.0, 0.0],
            [0.0, 0.0],
        )

    def test_timeout_transition(self) -> None:
        self.assert_transition_matches(
            EnvConfig(width=100, height=100, max_episode_steps=3, obstacle_count=0, min_spawn_distance=10),
            ObsConfig(ray_count=4, fov_sector_count=3, fov_samples_per_sector=2),
            RewardConfig(),
            {
                "wolf_pos": [20.0, 50.0],
                "wolf_vel": [0.0, 0.0],
                "sheep_pos": [80.0, 50.0],
                "sheep_vel": [0.0, 0.0],
                "step_count": 2,
            },
            [0.0, 0.0],
            [0.0, 0.0],
        )

    def test_full_default_schema_transition(self) -> None:
        self.assert_transition_matches(
            EnvConfig(width=140, height=110, max_episode_steps=400, obstacle_count=0, min_spawn_distance=10),
            ObsConfig(),
            RewardConfig(),
            {
                "wolf_pos": [30.0, 40.0],
                "wolf_vel": [2.0, 1.0],
                "sheep_pos": [100.0, 70.0],
                "sheep_vel": [-1.0, 2.0],
                "step_count": 123,
                "obstacles": [{"x": 65.0, "y": 52.0, "radius": 9.0}],
            },
            [0.25, -0.75],
            [-0.4, 0.3],
        )

    def test_manual_reset_layout_matches(self) -> None:
        env_cfg = EnvConfig(
            width=180,
            height=120,
            max_episode_steps=200,
            min_spawn_distance=10,
            wolf_spawn=[30.0, 40.0],
            sheep_spawn=[150.0, 90.0],
            manual_obstacles=[{"x": 90.0, "y": 60.0, "radius": 12.0}, {"x": 50.0, "y": 90.0, "radius": 6.0}],
        )
        obs_cfg = ObsConfig(ray_count=8, fov_sector_count=6, fov_samples_per_sector=3)
        py_env = WolfVsSheepPPOEnv(env_cfg, RewardConfig(), obs_cfg, seed=11)
        py_env.reset(seed=11)
        js = _run_js_case(
            {
                "seed": 11,
                "env_config": asdict(env_cfg),
                "obs_config": asdict(obs_cfg),
                "reward_config": asdict(RewardConfig()),
            }
        )
        assert py_env.world.wolf is not None
        assert py_env.world.sheep is not None
        np.testing.assert_allclose(js["state"]["wolf_pos"], py_env.world.wolf.pos, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(js["state"]["sheep_pos"], py_env.world.sheep.pos, rtol=1e-6, atol=1e-6)
        self.assertEqual(len(js["state"]["obstacles"]), len(py_env.world.obstacles))
        self.assertEqual(js["snapshot"]["config"]["obs_config"]["token_count"], obs_cfg.token_count)


if __name__ == "__main__":
    unittest.main()
