from __future__ import annotations

import csv
import io
from collections import deque
from pathlib import Path
from typing import Any, Iterable


MetricRow = dict[str, Any]


def _coerce_cell(value: str) -> Any:
    if value == "":
        return ""
    try:
        number = float(value)
    except ValueError:
        return value
    if number.is_integer():
        return int(number)
    return number


class MetricsStore:
    """Incrementally reads train.csv without reparsing the full file every tick."""

    def __init__(self, path: str | Path | None = None, max_rows: int | None = 5000):
        self.path = Path(path) if path else None
        self.max_rows = max_rows
        self.header: list[str] = []
        self.rows: deque[MetricRow] = deque(maxlen=max_rows)
        self._offset = 0
        self._pending = ""
        self._file_size = 0
        self._mtime = 0.0

    def set_path(self, path: str | Path) -> None:
        next_path = Path(path)
        if next_path != self.path:
            self.path = next_path
            self.reset()

    def set_window(self, max_rows: int | None) -> None:
        self.max_rows = max_rows
        self.rows = deque(self.rows, maxlen=max_rows)

    def reset(self) -> None:
        self.header = []
        self.rows.clear()
        self._offset = 0
        self._pending = ""
        self._file_size = 0
        self._mtime = 0.0

    def refresh(self) -> int:
        if self.path is None or not self.path.exists():
            return 0
        stat = self.path.stat()
        if stat.st_size < self._offset:
            self.reset()
        if stat.st_size == self._offset and stat.st_mtime == self._mtime:
            return 0

        with self.path.open("r", encoding="utf-8", newline="") as handle:
            handle.seek(self._offset)
            chunk = handle.read()
            self._offset = handle.tell()
        self._file_size = stat.st_size
        self._mtime = stat.st_mtime
        if not chunk:
            return 0

        text = self._pending + chunk
        if not text.endswith(("\n", "\r")):
            lines = text.splitlines(keepends=True)
            complete = "".join(lines[:-1])
            self._pending = lines[-1] if lines else text
        else:
            complete = text
            self._pending = ""
        if not complete:
            return 0
        return self._parse_complete_text(complete)

    def all_rows(self) -> list[MetricRow]:
        return list(self.rows)

    def latest(self) -> MetricRow | None:
        return self.rows[-1] if self.rows else None

    def latest_numeric(self, key: str) -> float | None:
        row = self.latest()
        if row is None:
            return None
        value = row.get(key)
        return float(value) if isinstance(value, (int, float)) else None

    def series(self, key: str, x_key: str = "update") -> tuple[list[float], list[float]]:
        xs: list[float] = []
        ys: list[float] = []
        for index, row in enumerate(self.rows, start=1):
            y_value = row.get(key)
            if not isinstance(y_value, (int, float)):
                continue
            x_value = row.get(x_key, index)
            if not isinstance(x_value, (int, float)):
                x_value = index
            xs.append(float(x_value))
            ys.append(float(y_value))
        return xs, ys

    def _parse_complete_text(self, text: str) -> int:
        if not self.header:
            reader = csv.reader(io.StringIO(text))
            try:
                self.header = next(reader)
            except StopIteration:
                return 0
            count = 0
            for raw_row in reader:
                if self._append_raw_row(raw_row):
                    count += 1
            return count

        reader = csv.reader(io.StringIO(text))
        count = 0
        for raw_row in reader:
            if raw_row == self.header:
                continue
            if self._append_raw_row(raw_row):
                count += 1
        return count

    def _append_raw_row(self, raw_row: Iterable[str]) -> bool:
        values = list(raw_row)
        if not values or not any(values):
            return False
        if len(values) < len(self.header):
            values.extend([""] * (len(self.header) - len(values)))
        row = {name: _coerce_cell(value) for name, value in zip(self.header, values)}
        self.rows.append(row)
        return True
