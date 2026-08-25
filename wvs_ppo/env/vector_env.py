from __future__ import annotations

import multiprocessing as mp
from dataclasses import asdict
from multiprocessing.connection import Connection
from typing import Dict, List, Sequence, Tuple

import numpy as np

from wvs_ppo.config import EnvConfig, ObsConfig, RewardConfig
from wvs_ppo.env.env import WolfVsSheepPPOEnv
from wvs_ppo.native import require_native_backend
from wvs_ppo.types import ACTION_DIM, ActionDict, Role

ObsList = List[Dict[Role, np.ndarray]]


def _split_counts(total: int, parts: int) -> List[int]:
    parts = max(1, min(int(parts), int(total)))
    base = int(total) // parts
    extra = int(total) % parts
    return [base + (1 if idx < extra else 0) for idx in range(parts)]


def resolve_env_workers(num_envs: int, requested_workers: int) -> int:
    if requested_workers == 0:
        cpu = mp.cpu_count() or 2
        return max(1, min(int(num_envs), max(1, cpu // 2)))
    return max(1, min(int(num_envs), int(requested_workers)))


RESULT_NAMES = {
    0: "running",
    1: "caught",
    2: "timeout",
    3: "both_crashed",
    4: "wolf_crashed",
    5: "sheep_crashed",
}


def result_name(result_code: int) -> str:
    return RESULT_NAMES.get(int(result_code), "unknown")


def _native_obs_to_list(obs: np.ndarray) -> ObsList:
    return [{"wolf": obs[idx, 0].copy(), "sheep": obs[idx, 1].copy()} for idx in range(obs.shape[0])]


def _native_stats_to_infos(stats: Dict[str, np.ndarray]) -> List[Dict[str, object]]:
    count = int(stats["result_code"].shape[0])
    infos: List[Dict[str, object]] = []
    for idx in range(count):
        result_code = int(stats["result_code"][idx])
        info: Dict[str, object] = {
            "result": result_name(result_code),
            "caught": bool(stats["caught"][idx]),
            "timeout": bool(stats["timeout"][idx]),
            "wolf_crashed": bool(stats["wolf_crashed"][idx]),
            "sheep_crashed": bool(stats["sheep_crashed"][idx]),
            "wolf_crash_speed": float(stats["wolf_crash_speed"][idx]),
            "sheep_crash_speed": float(stats["sheep_crash_speed"][idx]),
            "step_count": int(stats["step_count"][idx]),
            "distance": float(stats["distance"][idx]),
            "wolf_wall_clearance": float(stats["wolf_wall_clearance"][idx]),
            "sheep_wall_clearance": float(stats["sheep_wall_clearance"][idx]),
        }
        infos.append(info)
    return infos


def _action_vec(value: object) -> np.ndarray:
    vec = np.asarray(value, dtype=np.float32).reshape(-1)
    if vec.size < 2:
        return np.zeros(2, dtype=np.float32)
    return vec[:2].astype(np.float32, copy=False)


def _worker_loop(
    conn: Connection,
    worker_id: int,
    env_count: int,
    env_cfg: EnvConfig,
    reward_cfg: RewardConfig,
    obs_cfg: ObsConfig,
    seed: int,
) -> None:
    envs = [
        WolfVsSheepPPOEnv(env_cfg, reward_cfg, obs_cfg, seed=seed + worker_id * 100_000 + idx * 9973)
        for idx in range(env_count)
    ]
    observations: ObsList = []

    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                observations = [env.reset() for env in envs]
                conn.send(observations)
            elif cmd == "step":
                actions: Sequence[ActionDict] = payload
                next_observations: ObsList = []
                wolf_rewards = np.zeros(env_count, dtype=np.float32)
                sheep_rewards = np.zeros(env_count, dtype=np.float32)
                dones = np.zeros(env_count, dtype=np.bool_)
                infos: List[Dict[str, object]] = []

                for idx, (env, action) in enumerate(zip(envs, actions)):
                    next_obs, rewards, done, info = env.step(action)
                    wolf_rewards[idx] = float(rewards["wolf"])
                    sheep_rewards[idx] = float(rewards["sheep"])
                    dones[idx] = bool(done)
                    infos.append(info)
                    if done:
                        next_obs = env.reset()
                    next_observations.append(next_obs)

                observations = next_observations
                conn.send((observations, wolf_rewards, sheep_rewards, dones, infos))
            elif cmd == "close":
                conn.close()
                return
            else:
                raise RuntimeError(f"Unknown vector env command: {cmd}")
    except EOFError:
        return


class SerialVectorEnv:
    def __init__(self, num_envs: int, env_cfg: EnvConfig, reward_cfg: RewardConfig, obs_cfg: ObsConfig, seed: int):
        self.num_envs = int(num_envs)
        self.envs = [
            WolfVsSheepPPOEnv(env_cfg, reward_cfg, obs_cfg, seed=seed + idx * 9973)
            for idx in range(self.num_envs)
        ]
        self.observation_shape = self.envs[0].observation_shape

    def reset(self) -> ObsList:
        return [env.reset() for env in self.envs]

    def step(self, actions: Sequence[ActionDict]) -> Tuple[ObsList, Dict[Role, np.ndarray], np.ndarray, List[Dict[str, object]]]:
        next_observations: ObsList = []
        wolf_rewards = np.zeros(self.num_envs, dtype=np.float32)
        sheep_rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=np.bool_)
        infos: List[Dict[str, object]] = []

        for idx, (env, action) in enumerate(zip(self.envs, actions)):
            next_obs, rewards, done, info = env.step(action)
            wolf_rewards[idx] = float(rewards["wolf"])
            sheep_rewards[idx] = float(rewards["sheep"])
            dones[idx] = bool(done)
            infos.append(info)
            if done:
                next_obs = env.reset()
            next_observations.append(next_obs)

        return next_observations, {"wolf": wolf_rewards, "sheep": sheep_rewards}, dones, infos

    def close(self) -> None:
        return


class SubprocVectorEnv:
    def __init__(
        self,
        num_envs: int,
        env_workers: int,
        env_cfg: EnvConfig,
        reward_cfg: RewardConfig,
        obs_cfg: ObsConfig,
        seed: int,
    ):
        self.num_envs = int(num_envs)
        self.env_workers = resolve_env_workers(num_envs, env_workers)
        self.counts = _split_counts(self.num_envs, self.env_workers)
        self.ctx = mp.get_context("spawn")
        self.conns: List[Connection] = []
        self.processes: List[mp.Process] = []

        offset = 0
        for worker_id, count in enumerate(self.counts):
            parent_conn, child_conn = self.ctx.Pipe()
            process = self.ctx.Process(
                target=_worker_loop,
                args=(child_conn, worker_id, count, env_cfg, reward_cfg, obs_cfg, seed + offset * 9973),
                daemon=True,
            )
            process.start()
            child_conn.close()
            self.conns.append(parent_conn)
            self.processes.append(process)
            offset += count

        self.observation_shape = (obs_cfg.token_count, obs_cfg.token_feature_dim)

    def reset(self) -> ObsList:
        for conn in self.conns:
            conn.send(("reset", None))
        observations: ObsList = []
        for conn in self.conns:
            observations.extend(conn.recv())
        return observations

    def step(self, actions: Sequence[ActionDict]) -> Tuple[ObsList, Dict[Role, np.ndarray], np.ndarray, List[Dict[str, object]]]:
        start = 0
        for conn, count in zip(self.conns, self.counts):
            conn.send(("step", list(actions[start : start + count])))
            start += count

        observations: ObsList = []
        wolf_rewards: List[np.ndarray] = []
        sheep_rewards: List[np.ndarray] = []
        dones: List[np.ndarray] = []
        infos: List[Dict[str, object]] = []
        for conn in self.conns:
            obs, wolf_r, sheep_r, done, info = conn.recv()
            observations.extend(obs)
            wolf_rewards.append(wolf_r)
            sheep_rewards.append(sheep_r)
            dones.append(done)
            infos.extend(info)

        return (
            observations,
            {"wolf": np.concatenate(wolf_rewards), "sheep": np.concatenate(sheep_rewards)},
            np.concatenate(dones),
            infos,
        )

    def close(self) -> None:
        for conn in self.conns:
            try:
                conn.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for conn in self.conns:
            try:
                conn.close()
            except OSError:
                pass
        for process in self.processes:
            process.join(timeout=2.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)


class CppVectorEnv:
    supports_batched_rollout = True

    def __init__(
        self,
        num_envs: int,
        env_cfg: EnvConfig,
        reward_cfg: RewardConfig,
        obs_cfg: ObsConfig,
        seed: int,
        native_env_threads: int = 1,
    ):
        self.num_envs = int(num_envs)
        self.observation_shape = (obs_cfg.token_count, obs_cfg.token_feature_dim)
        backend = require_native_backend()
        self.env = backend.BatchedWolfSheepEnv(
            num_envs=self.num_envs,
            env_config=asdict(env_cfg),
            obs_config=asdict(obs_cfg),
            reward_config=asdict(reward_cfg),
            seed=int(seed),
            auto_reset=True,
            thread_count=max(1, int(native_env_threads)),
        )

    def reset_batched(self) -> np.ndarray:
        return np.asarray(self.env.reset(), dtype=np.float32).copy()

    def reset(self) -> ObsList:
        return _native_obs_to_list(self.reset_batched())

    def _pack_action_dicts(self, actions: Sequence[ActionDict]) -> np.ndarray:
        action_array = np.zeros((self.num_envs, 2, ACTION_DIM), dtype=np.float32)
        for idx, action in enumerate(actions):
            action_array[idx, 0] = _action_vec(action.get("wolf", np.zeros(ACTION_DIM, dtype=np.float32)))
            action_array[idx, 1] = _action_vec(action.get("sheep", np.zeros(ACTION_DIM, dtype=np.float32)))
        return action_array

    def step_batched(
        self,
        actions: np.ndarray,
        copy_observation: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        action_array = np.asarray(actions, dtype=np.float32)
        expected_shape = (self.num_envs, 2, ACTION_DIM)
        if action_array.shape != expected_shape:
            raise ValueError(f"actions must have shape {expected_shape}; got {action_array.shape}")
        obs, rewards, terminated, truncated, stats = self.env.step(np.ascontiguousarray(action_array))
        dones = np.logical_or(terminated, truncated).astype(np.bool_, copy=False)
        obs_array = np.asarray(obs, dtype=np.float32)
        if copy_observation:
            obs_array = obs_array.copy()
        return (
            obs_array,
            np.asarray(rewards, dtype=np.float32),
            dones,
            stats,
        )

    def step(self, actions: Sequence[ActionDict]) -> Tuple[ObsList, Dict[Role, np.ndarray], np.ndarray, List[Dict[str, object]]]:
        obs, rewards, dones, stats = self.step_batched(self._pack_action_dicts(actions))
        return (
            _native_obs_to_list(obs),
            {"wolf": rewards[:, 0].copy(), "sheep": rewards[:, 1].copy()},
            dones.copy(),
            _native_stats_to_infos(stats),
        )

    def close(self) -> None:
        return


def make_vector_env(
    num_envs: int,
    env_workers: int,
    env_cfg: EnvConfig,
    reward_cfg: RewardConfig,
    obs_cfg: ObsConfig,
    seed: int,
    backend: str = "python",
    native_env_threads: int = 1,
):
    if str(backend).lower() in {"cpp", "native"}:
        return CppVectorEnv(num_envs, env_cfg, reward_cfg, obs_cfg, seed, native_env_threads)
    if str(backend).lower() != "python":
        raise ValueError(f"Unknown env backend: {backend}")
    workers = resolve_env_workers(num_envs, env_workers)
    if workers <= 1:
        return SerialVectorEnv(num_envs, env_cfg, reward_cfg, obs_cfg, seed)
    return SubprocVectorEnv(num_envs, workers, env_cfg, reward_cfg, obs_cfg, seed)
