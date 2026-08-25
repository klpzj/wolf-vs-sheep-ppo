from __future__ import annotations

import re
import time


RUN_ID_AUTO = "auto"
RUN_ID_TIMESTAMP_PATTERN = re.compile(r"^\d{8}_\d{6}_\d{6}$")


def make_run_id() -> str:
    return f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000:06d}"


def is_auto_run_id(value: object) -> bool:
    run_id = str(value or "").strip()
    return not run_id or run_id.lower() == RUN_ID_AUTO


def is_generated_run_id(value: object) -> bool:
    return bool(RUN_ID_TIMESTAMP_PATTERN.fullmatch(str(value or "").strip()))


def should_refresh_run_id(value: object) -> bool:
    return is_auto_run_id(value) or is_generated_run_id(value)
