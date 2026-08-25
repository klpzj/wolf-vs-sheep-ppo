from __future__ import annotations

import unittest

from wvs_ppo.web_game.session import GameSession


class WebGameTests(unittest.TestCase):
    def test_session_snapshot_and_tick(self) -> None:
        session = GameSession(".")
        try:
            session.configure(
                {
                    "backend": "python",
                    "wolf_source": "rule",
                    "sheep_source": "rule",
                    "mode": "ai-vs-ai",
                    "env_config": {"width": 120, "height": 90, "obstacle_count": 1},
                    "obs_config": {"ray_count": 8, "fov_sector_count": 6},
                    "fps": 30,
                }
            )
            before = session.snapshot()
            session.tick()
            after = session.snapshot()
        finally:
            session.close()

        self.assertEqual(before["type"], "state")
        self.assertEqual(before["render"]["width"], 120)
        self.assertEqual(before["render"]["height"], 90)
        self.assertIn("wolf", before["render"])
        self.assertIn("sheep", before["render"])
        self.assertIn("obstacles", before["render"])
        self.assertEqual(after["stats"]["step"], 1)
        self.assertEqual(after["stats"]["backend"], "python")


if __name__ == "__main__":
    unittest.main()
