from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QProcess, Signal


class TrainingProcessManager(QObject):
    started = Signal()
    output = Signal(str)
    error_output = Signal(str)
    finished = Signal(int)
    failed = Signal(str)

    def __init__(self, project_root: str | Path, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.project_root = Path(project_root)
        self.process: QProcess | None = None
        self.stop_file: Path | None = None

    def is_running(self) -> bool:
        return self.process is not None and self.process.state() != QProcess.ProcessState.NotRunning

    def start(self, command: list[str], stop_file: str | Path | None = None) -> bool:
        if self.is_running():
            self.failed.emit("training process is already running")
            return False
        if stop_file:
            self.stop_file = self._resolve_path(stop_file)
            if self.stop_file.exists():
                self.stop_file.unlink()
        else:
            self.stop_file = None

        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(self.project_root))
        self.process.setProgram(command[0])
        self.process.setArguments(command[1:])
        self.process.readyReadStandardOutput.connect(self._read_stdout)
        self.process.readyReadStandardError.connect(self._read_stderr)
        self.process.errorOccurred.connect(self._error_occurred)
        self.process.finished.connect(self._finished)
        self.process.start()
        if not self.process.waitForStarted(3000):
            message = self.process.errorString()
            self.process = None
            self.failed.emit(message)
            return False
        self.started.emit()
        return True

    def request_stop(self) -> None:
        if self.stop_file is None:
            return
        self.stop_file.parent.mkdir(parents=True, exist_ok=True)
        self.stop_file.write_text("stop\n", encoding="utf-8")

    def force_stop(self) -> None:
        if self.process is not None:
            self.process.kill()

    def _resolve_path(self, value: str | Path) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return self.project_root / path

    def _read_stdout(self) -> None:
        if self.process is None:
            return
        text = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if text:
            self.output.emit(text)

    def _read_stderr(self) -> None:
        if self.process is None:
            return
        text = bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")
        if text:
            self.error_output.emit(text)

    def _error_occurred(self, _error: QProcess.ProcessError) -> None:
        if self.process is not None:
            self.failed.emit(self.process.errorString())

    def _finished(self, exit_code: int, _exit_status: QProcess.ExitStatus) -> None:
        self.finished.emit(int(exit_code))
        self.process = None
