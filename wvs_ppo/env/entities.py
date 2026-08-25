from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class Entity:
    pos: np.ndarray
    vel: np.ndarray
    radius: float
    max_speed: float
    color: Tuple[int, int, int]
    name: str = "entity"

    @classmethod
    def create(
        cls,
        x: float,
        y: float,
        radius: float,
        max_speed: float,
        color: Tuple[int, int, int],
        name: str,
    ) -> "Entity":
        return cls(
            pos=np.array([float(x), float(y)], dtype=np.float32),
            vel=np.zeros(2, dtype=np.float32),
            radius=float(radius),
            max_speed=float(max_speed),
            color=color,
            name=name,
        )

    def copy(self) -> "Entity":
        return Entity(
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            radius=self.radius,
            max_speed=self.max_speed,
            color=self.color,
            name=self.name,
        )
