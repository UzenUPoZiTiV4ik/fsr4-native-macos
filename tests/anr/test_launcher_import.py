"""Exercise the Swift importer in isolation. No ANR data is checked in."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = Path(os.getenv("ANR_RUNTIME", ROOT / "out/anr_runtime_v20"))


@unittest.skipUnless(sys.platform == "darwin", "macOS launcher")
class LauncherImport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.root = Path(scratch.name)
        cls.binary = cls.root / "import"
        main = cls.root / "main.swift"
        main.write_text("""
import Foundation
do {
    try ANRRuntime.install(from: URL(fileURLWithPath: CommandLine.arguments[1]),
                           into: URL(fileURLWithPath: CommandLine.arguments[2]))
} catch { print(error); exit(1) }
""")
        subprocess.run(["xcrun", "swiftc", "-swift-version", "6", "-module-cache-path",
                        cls.root / "cache", ROOT / "tools/installer/Sources/ANRRuntime.swift",
                        main, "-o", cls.binary], check=True)

    def run_import(self, source, destination, expected):
        result = subprocess.run([self.binary, source, destination], env={"PATH": ""},
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def test_reject_unprepared(self):
        source = self.root / "raw"
        source.mkdir()
        destination = self.root / "absent"
        self.run_import(source, destination, 1)
        (source / "manifest.json").write_text('{"schema":"fsr4_anr_runtime_v2"}')
        self.run_import(source, destination, 1)
        self.assertFalse(destination.exists())

    @unittest.skipUnless((RUNTIME / "manifest.json").is_file(), "requires locally built ANR runtime")
    def test_import_and_replacement(self):
        source = self.root / "prepared"
        shutil.copytree(RUNTIME, source)
        dest = self.root / "managed"
        self.run_import(source, dest, 0)
        first = (dest / "current").resolve(strict=True)
        self.run_import(source, dest, 0)
        second = (dest / "current").resolve(strict=True)
        self.assertNotEqual(first, second)
        self.assertTrue(first.is_dir())
        asset = source / "kernels.metallib"
        data = asset.read_bytes()
        asset.write_bytes(bytes(len(data)))
        self.run_import(source, dest, 1)
        self.assertEqual((dest / "current").resolve(strict=True), second)
        self.assertEqual((second / asset.name).read_bytes(), data)
        asset.unlink()
        asset.symlink_to(second / asset.name)
        self.run_import(source, dest, 1)
        self.assertEqual((dest / "current").resolve(strict=True), second)
