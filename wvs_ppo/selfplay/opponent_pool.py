from __future__ import annotations

import random
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List

from wvs_ppo.types import Role


class OpponentPool:
    def __init__(self, max_size: int = 20):
        self.max_size = int(max_size)
        self._items: Dict[Role, Deque[Path]] = {"wolf": deque(maxlen=max_size), "sheep": deque(maxlen=max_size)}

    def add(self, role: Role, path: str | Path) -> None:
        self._items[role].append(Path(path))

    def sample(self, role: Role) -> Path | None:
        items = [path for path in self._items[role] if path.exists()]
        if not items:
            return None
        return random.choice(items)

    def list(self, role: Role) -> List[Path]:
        return list(self._items[role])
