# SPDX-License-Identifier: MIT
"""FSR 4.1.2 Lite POST: the Metal 4 projection keeps its weights and refuses unknown shaders."""

import random
import re
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from fsr412.post_mpp import lower_projection, pack_weights  # noqa: E402


class PostProjection(unittest.TestCase):
    def sources(self):
        found = sorted(path for name in ("post_direct", "post_wide")
                       for path in (ROOT / "build").glob(f"fsr412_*_o1_*_pc1_v*/{name}.metal")
                       if (path.parent / f"{name}_mpp.metal").is_file())
        if not found:
            self.skipTest("no compiled Lite POST with an MPP projection in build/")
        return found

    def test_matrix_gives_the_scalar_dot_products(self):
        rng = random.Random(7)
        words = [rng.randrange(1 << 32) for _ in range(128)]
        signed = struct.unpack("<512b", struct.pack("<128I", *words))
        matrix = struct.unpack("<512b", pack_weights(words))
        cell = [rng.randrange(-128, 128) for _ in range(16)]
        for output in range(32):
            self.assertEqual(sum(cell[k] * matrix[k * 32 + output] for k in range(16)),
                             sum(cell[k] * signed[output * 16 + k] for k in range(16)))
        with self.assertRaises(ValueError):
            pack_weights(words[:-1])

    def test_only_the_projection_and_filter_change(self):
        for path in self.sources():
            source = path.read_text()
            result, weights = lower_projection(source)
            self.assertEqual(len(weights), 512)
            self.assertEqual(result, path.with_name(path.stem + "_mpp.metal").read_text())
            self.assertNotIn("fsr412CacheWord", result)
            for pattern in (r"^.*\.write\(.*$", r"^.*r_input_color\.read.*$", r"^.*precise::max\(\(exp.*$"):
                self.assertEqual(re.findall(pattern, source, re.M), re.findall(pattern, result, re.M))

    def test_unknown_filter_is_rejected(self):
        source = self.sources()[0].read_text()
        for old, new in (("2.2634675502777099609375", "2.25"), ("fsr412TapBase + 2u", "fsr412TapBase + 3u"),
                         ("* 0.0009765625", "* 0.001953125")):
            self.assertIn(old, source)
            with self.assertRaises(ValueError):
                lower_projection(source.replace(old, new, 1))


if __name__ == "__main__":
    unittest.main()
