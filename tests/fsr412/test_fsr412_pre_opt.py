# SPDX-License-Identifier: MIT
"""Coverage of both staged PRE footprints and all linear PRE inventory shapes."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from fsr412 import compile_fsr412 as compiler
from fsr412.lossy_shaders import apply_lossy_pre
from fsr412.optimization import POST_WIDE_SIDE, direct_color_tile, input_color_cache, post_color_tile, post_exposure, pre_quad_routing
from fsr412.pre_opt import PRE_TILE_SIDE, PRE_WIDE_SIDE, pre_exposure, pre_tile, reduced_grid_pre


class PreTile(unittest.TestCase):
    def test_direct_color_inventory(self):
        if not (ROOT / "build/fsr412_model/lite-shaders").is_dir():
            self.skipTest("no imported Lite shader inventory")
        for row in json.loads(compiler.CATALOG.read_text())["shaders"]:
            if row["stage"] not in ("pre", "post") or row.get("colorspace") != 0:
                continue
            with self.subTest(stage=row["stage"], shader=row["sha256"]):
                source = compiler.signed_square(compiler.source_for(row).read_text())
                if row["stage"] == "pre":
                    cached, formula = input_color_cache(source, 4)
                    routed = pre_quad_routing(pre_exposure(cached, False), direct=True)
                    self.assertEqual(routed.count("quad_broadcast("), 4)
                    self.assertIn("constant type_ByteAddressBuffer& InitializerBuffer", routed)
                    tiled = pre_tile(routed)
                    wide = pre_tile(routed, PRE_WIDE_SIDE)
                    self.assertIn("fsr412ColorTile[400]", wide)
                    self.assertIn("index < 400u; index += 256u", wide)
                    self.assertEqual("fsr412DepthTile[400]" in wide, bool(row["low_res_mv"]))
                    if row["low_res_mv"]:
                        reduced = reduced_grid_pre(source)
                        self.assertEqual(reduced.count("r_input_color.read("), 4)
                        self.assertNotIn("rw_reprojected_color", reduced)
                        self.assertNotIn("r_prepared_color", reduced)
                else:
                    source = compiler.external_post_cnb(source, row["tier"])
                    cached, formula = input_color_cache(source, 9)
                    exposed = post_exposure(cached)
                    tiled = post_color_tile(exposed)
                    wide = post_color_tile(exposed, POST_WIDE_SIDE)
                    self.assertIn("fsr412PostTile[1444]", wide)
                    self.assertEqual(wide.count("fsr412_post_read(fsr412PostTile,"), 9)

                for variant in (tiled, wide):
                    direct = direct_color_tile(variant, formula)
                    self.assertNotIn("r_prepared_color", direct)
                    self.assertEqual(direct.count("r_input_color.read("), 1)
                    self.assertLess(direct.index("threadgroup_barrier("),
                                    direct.index("break;", direct.index("kernel void")))
                    with self.assertRaises(ValueError):
                        direct_color_tile(direct, formula)
                with self.assertRaises(ValueError):
                    direct_color_tile(tiled, "unexpected")

    def test_fp32_coverage(self):
        limit = np.float32((PRE_TILE_SIDE - 3) / 18)
        self.check_coverage(PRE_TILE_SIDE, [1 / 7680, 1 / 3, .5, 2 / 3,
                                           np.nextafter(limit, np.float32(0)), limit])
        self.check_coverage(PRE_WIDE_SIDE, [11 / 16, 1321 / 1920, .75, .83,
                                           1919 / 1920, 7679 / 7680, 1])

    def check_coverage(self, side, scales):
        # Include the first/last groups, half-way ties and the host guard's
        # inclusive limit. All operations before floor/rint stay in float32.
        groups = np.arange(0, 7680, 16, dtype=np.float32)[:, None]
        pixels = groups + np.arange(16, dtype=np.float32)
        for inv in np.float32(scales):
            origin = np.floor(groups * inv) - 2
            offset = np.float32(.5) * inv - np.float32(.5)
            for jitter in (-1, -.5, 0, .5, 1):
                color = np.floor((pixels * inv + offset) + jitter) - origin
                self.assertGreaterEqual(color.min(), 0)
                self.assertLess(color.max() + 1, side)
            for delta in (-1, 0, 1):
                depth = np.rint((pixels + delta) * inv + offset) - origin
                self.assertGreaterEqual(depth.min(), 0)
                self.assertLess(depth.max(), side)

    def test_linear_pre_variants(self):
        if not (ROOT / "build/fsr412_model/lite-shaders").is_dir():
            self.skipTest("no imported Lite shader inventory")
        rows = json.loads(compiler.CATALOG.read_text())["shaders"]
        for row in rows:
            if row["stage"] != "pre" or row.get("colorspace") != 0:
                continue
            prepared, _ = input_color_cache(compiler.signed_square(compiler.source_for(row).read_text()), 4)
            for stage in ("strict", "lossy", "reuse") if row["tier"] <= 2160 else ("strict",):
                with self.subTest(shader=row["sha256"], stage=stage):
                    text = prepared
                    if stage != "strict":
                        text = apply_lossy_pre(text, row["tier"], low_res_mv=bool(row["low_res_mv"]),
                                               depth_inverted=bool(row["depth_inverted"]), reuse_only=stage == "reuse")
                    text = pre_exposure(text, skip_roundtrip=stage != "strict")
                    if stage != "reuse":
                        text = pre_quad_routing(text)
                    tiled = pre_tile(text)
                    self.assertEqual(tiled.count("r_prepared_color.read("), 1)
                    self.assertEqual(tiled.count("fsr412DepthTile[fsr412LaneIndex] = r_depth.read(uint2(fsr412Coord)"),
                                     int(bool(row["low_res_mv"])))
                    self.assertNotIn("r_depth.read(uint2(uint2(_", tiled)
                    self.assertLess(tiled.index("threadgroup_barrier("), tiled.index("break;", tiled.index("kernel void")))
                    self.assertEqual("fsr412Unchanged" in tiled, stage != "strict")
                    self.assertEqual(tiled.count("r_input_exposure.read("), 0 if row["auto_exposure"] else 1)
                    self.assertEqual(tiled.count("r_auto_exposure_texture.gather(") +
                                     tiled.count("r_auto_exposure_texture.read("), 1)
                    with self.assertRaises(ValueError):
                        pre_tile(tiled)
