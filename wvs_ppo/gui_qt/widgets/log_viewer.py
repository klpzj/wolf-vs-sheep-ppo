from __future__ import annotations

from collections import deque

from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLineEdit, QPlainTextEdit, QPushButton, QWidget


class LogViewerWidget(QWidget):
    FILTERS = ("全部", "update", "checkpoint", "warning", "error")

    def __init__(self, max_lines: int = 10000) -> None:
        super().__init__()
        self.lines: deque[tuple[str, str]] = deque(maxlen=max_lines)

        container = QHBoxLayout()
        self.filter_box = QComboBox()
        self.filter_box.addItems(self.FILTERS)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索日志")
        self.copy_button = QPushButton("复制选中")
        self.clear_button = QPushButton("清空显示")
        container.addWidget(self.filter_box)
        container.addWidget(self.search_edit, stretch=1)
        container.addWidget(self.copy_button)
        container.addWidget(self.clear_button)

        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)

        outer = self.layout()
        if outer is None:
            from PySide6.QtWidgets import QVBoxLayout

            outer = QVBoxLayout(self)
        outer.addLayout(container)
        outer.addWidget(self.text, stretch=1)

        self.filter_box.currentTextChanged.connect(self.rebuild)
        self.search_edit.textChanged.connect(self.rebuild)
        self.copy_button.clicked.connect(self.copy_selected)
        self.clear_button.clicked.connect(self.clear)

    def append_output(self, text: str) -> None:
        for line in text.splitlines():
            self.lines.append((line, _classify_line(line)))
        self.rebuild(keep_scroll=True)

    def append_line(self, line: str) -> None:
        self.lines.append((line, _classify_line(line)))
        self.rebuild(keep_scroll=True)

    def clear(self) -> None:
        self.lines.clear()
        self.text.clear()

    def copy_selected(self) -> None:
        selected = self.text.textCursor().selectedText()
        if selected:
            QGuiApplication.clipboard().setText(selected.replace("\u2029", "\n"))

    def rebuild(self, *_args: object, keep_scroll: bool = False) -> None:
        filter_name = self.filter_box.currentText()
        needle = self.search_edit.text().strip().lower()
        filtered: list[str] = []
        for line, kind in self.lines:
            if filter_name != "全部" and kind != filter_name:
                continue
            if needle and needle not in line.lower():
                continue
            filtered.append(line)
        self.text.setPlainText("\n".join(filtered))
        if keep_scroll:
            scrollbar = self.text.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())


def _classify_line(line: str) -> str:
    lower = line.lower()
    if "traceback" in lower or " error" in lower or lower.startswith("error") or "failed" in lower:
        return "error"
    if "warning" in lower or "skipped" in lower or "nan" in lower or "inf" in lower:
        return "warning"
    if line.startswith("update="):
        return "update"
    if "checkpoint" in lower or "saved=" in lower or ".pt" in lower:
        return "checkpoint"
    return "全部"
