"""Standalone Transformer + PPO wolf-vs-sheep package."""

from __future__ import annotations

import os


def _pin_cpu_math_threads() -> None:
    # Keep vector-env worker processes from each spawning a full BLAS/OpenMP pool.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"


_pin_cpu_math_threads()

__all__ = ["__version__"]
__version__ = "0.1.0"
