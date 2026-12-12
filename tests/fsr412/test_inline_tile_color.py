# SPDX-License-Identifier: MIT
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from fsr412 import compile_fsr412 as compiler
from fsr412.optimization import (color_cache_source, inline_tile_color, input_color_cache,
                                 post_color_tile, post_exposure, pre_quad_routing)
from fsr412.pre_opt import pre_exposure, pre_tile


class InlineTileColor(unittest.TestCase):
    def test_manual_linear_inventory(self):
        if not (ROOT / "build/fsr412_model/lite-shaders").is_dir():
            self.skipTest("no imported Lite shader inventory")
        rows = json.loads(compiler.CATALOG.read_text())["shaders"]
        for tier in (1080, 2160):
            opts = dict(cs=0, ae=0, up=0, di=1, lm=1, jm=0)
            post = compiler.pick(rows, "post", tier, opts)
            raw = compiler.external_post_cnb(compiler.source_for(post).read_text(), tier)
            text, formula = input_color_cache(compiler.signed_square(raw), 9)
            tiled = post_color_tile(post_exposure(text))
            prepare = color_cache_source(text, formula)
            result = inline_tile_color(tiled, prepare, "post")
            self.assertNotIn("r_prepared_color", result)
            self.assertIn("fsr412Exposure / MLSR_Optimized_Constants.preExposure", result)
            with self.assertRaises(ValueError):
                inline_tile_color(text, prepare, "post")
            for di in (0, 1):
                for lm in (0, 1):
                    for jm in (0, 1):
                        row = compiler.pick(rows, "pre", tier, dict(opts, di=di, lm=lm, jm=jm))
                        raw = compiler.signed_square(compiler.source_for(row).read_text())
                        text, pre_formula = input_color_cache(raw, 4)
                        self.assertEqual(pre_formula, formula)
                        tiled = pre_tile(pre_quad_routing(pre_exposure(text, skip_roundtrip=False)))
                        result = inline_tile_color(tiled, prepare, "pre")
                        self.assertNotIn("r_prepared_color", result)
                        self.assertIn("r_auto_exposure_texture.read(uint2(0u), 0u).x /", result)
