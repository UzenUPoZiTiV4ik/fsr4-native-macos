# SPDX-License-Identifier: MIT
"""CPU-only runtime_path resolution cache regression; no model, GPU or Wine bottle.

White-box: the probe binary includes anr_live.mm textually and exercises the
anonymous-namespace runtime_path against temporary fake runtime directories.
Covers transient-copy positives, the zero-IO stable-V2 fast path, env base
switches, negative/v1 TTL re-probing and bounded cache growth.
"""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


@unittest.skipUnless(sys.platform=="darwin" and shutil.which("xcrun"),"needs the macOS Metal SDK")
class AnrRuntimePathTest(unittest.TestCase):
    def test_runtime_path_cache(self):
        with tempfile.TemporaryDirectory(prefix="fsr4-anr-runtime-path-") as temporary:
            build=Path(temporary)
            sdk=subprocess.check_output(["xcrun","--sdk","macosx","--show-sdk-path"],text=True).strip()
            src_includes=[ROOT/"src",ROOT/"src/common",ROOT/"src/live",ROOT/"src/fsr402",
                          ROOT/"src/fsr41x",ROOT/"src/anr",ROOT/"src/netal"]
            src_flags=[flag for include in src_includes for flag in ("-I",str(include))]
            command=["xcrun","clang++","-std=c++17","-O2","-mmacosx-version-min=26.0",
                     "-isysroot",sdk,*src_flags,"-fobjc-arc",
                     str(ROOT/"tests/anr/anr_runtime_path_test.mm"),str(ROOT/"src/anr/anr_runtime.mm"),
                     "-framework","Foundation","-framework","Metal","-o",str(build/"runtime_path_test")]
            result=subprocess.run(command,capture_output=True,text=True,timeout=180)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            probe=subprocess.run([str(build/"runtime_path_test")],capture_output=True,text=True,timeout=60)
            self.assertEqual(probe.returncode,0,probe.stdout+probe.stderr)
            self.assertIn("runtime_path cache test passed",probe.stdout)


if __name__=="__main__":unittest.main()
