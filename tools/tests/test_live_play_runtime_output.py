from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[2]


@unittest.skipUnless(shutil.which("cmake"), "CMake is required")
class LivePlayRuntimeOutputTests(unittest.TestCase):
    def configure(self, links: str, *, enabled: bool = True, configuration: str = "RelWithDebInfo"):
        with tempfile.TemporaryDirectory(prefix="arc-live-entry-") as temporary:
            root = pathlib.Path(temporary)
            module = (ROOT / "cmake/ARCRuntimeOutput.cmake").as_posix()
            (root / "CMakeLists.txt").write_text(
                f'''cmake_minimum_required(VERSION 3.20)
project(EntryContract NONE)
include("{module}")
set(WIN32 TRUE)
set(CMAKE_CONFIGURATION_TYPES "{configuration}")
set(ARC_ENABLE_LIVE_PLAY_DEV {"ON" if enabled else "OFF"})
add_library(ARC::PlatformWindowsLivePlayEntry INTERFACE IMPORTED)
add_library(ARC::PlatformWindowsPackagedEntry INTERFACE IMPORTED)
add_library(Game INTERFACE)
add_library(Wrapper INTERFACE)
{links}
_arc_validate_windows_live_play_output(Game client)
''', encoding="utf-8")
            return subprocess.run(
                ["cmake", "-S", str(root), "-B", str(root / "build")],
                text=True, capture_output=True, timeout=60)

    def test_accepts_development_entry_through_a_wrapper_and_alias(self):
        result = self.configure('''
add_library(CustomEntry ALIAS ARC::PlatformWindowsLivePlayEntry)
target_link_libraries(Wrapper INTERFACE CustomEntry)
target_link_libraries(Game INTERFACE Wrapper)
''')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_rejects_legacy_project_ignoring_development_option(self):
        result = self.configure('target_link_libraries(Game INTERFACE ARC::PlatformWindowsPackagedEntry)')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must link ARC::PlatformWindowsLivePlayEntry", result.stderr)

    def test_rejects_shipping_entry_leak_even_without_opt_in(self):
        result = self.configure('target_link_libraries(Game INTERFACE ARC::PlatformWindowsLivePlayEntry)',
                                enabled=False, configuration="Shipping")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Shipping runtime must not link", result.stderr)

    def test_accepts_ordinary_shipping_entry(self):
        result = self.configure('target_link_libraries(Game INTERFACE ARC::PlatformWindowsPackagedEntry)',
                                enabled=False, configuration="Shipping")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_cycle_does_not_hide_a_missing_entry(self):
        result = self.configure('''
target_link_libraries(Game INTERFACE Wrapper)
target_link_libraries(Wrapper INTERFACE Game)
''')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must link ARC::PlatformWindowsLivePlayEntry", result.stderr)


if __name__ == "__main__":
    unittest.main()
