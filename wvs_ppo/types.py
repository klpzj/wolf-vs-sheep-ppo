from __future__ import annotations

from typing import Dict, Literal

Role = Literal["wolf", "sheep"]
ActionDict = Dict[Role, object]

ACTION_DIM = 2
ROLES: tuple[Role, Role] = ("wolf", "sheep")
