from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from wvs_ppo.runners.train_cli import (
    TerminalTrainingPanel,
    _clip_display,
    _display_width,
    _wrap_display,
    inspect_training_checkpoints,
    osc52_clipboard_sequence,
)


class TrainCliPanelTests(unittest.TestCase):
    def test_dry_run_command_uses_project_root_and_preset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            panel = TerminalTrainingPanel(project_root=root, persist=False)
            panel.apply_named_preset("快速 smoke test")
            panel.values["env_backend"] = "cpp"
            panel.values["native_env_threads"] = 2
            command = panel.dry_run_command()

        self.assertEqual(command[1], "-u")
        self.assertEqual(command[2], str(root / "scripts" / "train_ppo.py"))
        self.assertIn("--updates", command)
        self.assertEqual(command[command.index("--updates") + 1], "1")
        self.assertEqual(command[command.index("--num-envs") + 1], "2")
        self.assertEqual(command[command.index("--env-backend") + 1], "cpp")
        self.assertEqual(command[command.index("--native-env-threads") + 1], "2")

    def test_checkpoint_inspection_ignores_empty_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            panel = TerminalTrainingPanel(project_root=tmp, persist=False)
            panel.values["wolf_checkpoint"] = ""
            panel.values["sheep_checkpoint"] = ""
            panel.values["wolf_opponent_checkpoint"] = ""
            panel.values["sheep_opponent_checkpoint"] = ""
            reports = inspect_training_checkpoints(panel.values, tmp)

        self.assertEqual(reports, [])

    def test_checkpoint_path_prompt_can_be_cleared(self) -> None:
        self.assertEqual(TerminalTrainingPanel._prompt_value("", "old.pt"), "old.pt")
        self.assertEqual(TerminalTrainingPanel._prompt_value("", "old.pt", allow_empty=True), "")
        self.assertEqual(TerminalTrainingPanel._prompt_value(" new.pt ", "old.pt", allow_empty=True), "new.pt")

    def test_osc52_clipboard_sequence_encodes_text(self) -> None:
        sequence = osc52_clipboard_sequence("copy me")

        self.assertEqual(sequence, "\033]52;c;Y29weSBtZQ==\a")

    def test_copy_command_does_not_append_command_to_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            panel = TerminalTrainingPanel(project_root=root, persist=False)
            panel._copy_text_to_clipboard = lambda _text: None
            panel._copy_command()

        log_text = "\n".join(panel.log_lines)
        self.assertIn("command copied", log_text)
        self.assertNotIn("scripts/train_ppo.py", log_text)

    def test_toolbar_buttons_have_actions(self) -> None:
        rows = TerminalTrainingPanel._toolbar_button_rows()
        actions = {action for row in rows for _label, action in row}

        self.assertIn("edit", actions)
        self.assertIn("start", actions)
        self.assertIn("graceful_stop", actions)
        self.assertIn("quit", actions)
        self.assertNotIn("latest_checkpoints", actions)
        self.assertEqual(_display_width("[编辑 Enter]"), 12)

    def test_display_wrapping_handles_wide_text(self) -> None:
        self.assertEqual(_clip_display("编辑abc", 6), "编辑ab")
        self.assertEqual(_wrap_display("编辑abc保存", 6), ["编辑ab", "c保存"])

    def test_visible_log_lines_wrap_tail(self) -> None:
        panel = TerminalTrainingPanel(project_root=".", persist=False)
        panel.log_lines.clear()
        panel._append_log("alpha")
        panel._append_log("编辑abc保存")

        self.assertEqual(panel._visible_log_lines(3, 6), ["alpha", "编辑ab", "c保存"])
        self.assertEqual(panel._visible_log_lines(2, 6), ["编辑ab", "c保存"])


if __name__ == "__main__":
    unittest.main()
