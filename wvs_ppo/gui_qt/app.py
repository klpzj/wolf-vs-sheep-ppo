from __future__ import annotations


def main() -> None:
    try:
        from wvs_ppo.gui_qt.main_window import main as run_main_window
    except ModuleNotFoundError as exc:
        if exc.name in {"PySide6", "pyqtgraph"}:
            raise SystemExit("Qt GUI dependencies are missing. Install with: pip install -e .[gui]") from exc
        raise

    run_main_window()
