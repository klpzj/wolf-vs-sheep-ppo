from __future__ import annotations

from typing import Set

from wvs_ppo.types import Role


class RoleScheduler:
    def __init__(self, mode: str = "both", switch_interval: int = 25):
        self.mode = mode
        self.switch_interval = max(1, int(switch_interval))

    def roles_for_update(self, update_index: int) -> Set[Role]:
        if self.mode == "both":
            return {"wolf", "sheep"}
        if self.mode == "wolf":
            return {"wolf"}
        if self.mode == "sheep":
            return {"sheep"}
        if self.mode == "alternate":
            phase = (int(update_index) // self.switch_interval) % 2
            return {"wolf"} if phase == 0 else {"sheep"}
        raise ValueError(f"Unknown training mode: {self.mode}")

    def label(self, update_index: int) -> str:
        return "+".join(sorted(self.roles_for_update(update_index)))
