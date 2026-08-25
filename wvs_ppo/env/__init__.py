from .env import WolfVsSheepPPOEnv


def register_gym_envs() -> tuple[str, ...]:
    from .gym_env import register_gym_envs as _register_gym_envs

    return _register_gym_envs()


__all__ = ["WolfVsSheepPPOEnv", "register_gym_envs"]
