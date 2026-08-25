#!/usr/bin/env python
"""
Entry point: launch the unified game launcher (settings panel + game in one window).

Usage:
    python scripts/play_unified.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Add project root to sys.path so that `wvs_ppo` is importable.
_project_root = Path(__file__).resolve().parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from wvs_ppo.runners.unified_game import main


if __name__ == "__main__":
    main()
