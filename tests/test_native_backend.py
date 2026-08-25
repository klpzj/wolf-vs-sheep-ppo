from __future__ import annotations

import unittest

from wvs_ppo.native import _wvs_core, require_native_backend


class NativeBackendTests(unittest.TestCase):
    def test_backend_info_when_extension_is_available(self) -> None:
        if _wvs_core is None:
            self.skipTest("native extension is not built")
        info = require_native_backend().backend_info()
        self.assertEqual(info["backend"], "cpp")
        self.assertEqual(info["version"], "0.1.0")
        self.assertIn(info["threading"], {"single", "native"})


if __name__ == "__main__":
    unittest.main()
