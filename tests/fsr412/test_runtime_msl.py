# SPDX-License-Identifier: MIT
"""CPU tests for distributing generated MSL without the offline Metal compiler."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.fsr412 import compile_fsr412 as compiler
from tools.native.build_runtime import export_graph, variant


class RuntimeSourceTests(unittest.TestCase):
    def test_color_transfer_preserves_powers_and_rewrites_scalar_squares(self):
        for exponent in ("2.400000095367431640625", "78.84375"):
            transfer = f"powr(rgb, float3({exponent}))"
            self.assertEqual(compiler.signed_square(transfer + " + powr(x, 2.0)"),
                             transfer + " + ((x) * (x))")
        with self.assertRaises(ValueError):
            compiler.signed_square("powr(x, 3.0)")

    def test_source_emission_skips_metal_tools(self):
        with patch.object(compiler, "run") as run:
            self.assertEqual(compiler.stage_library(Path("pre"), True), Path("pre.metal"))
            run.assert_not_called()
            self.assertEqual(compiler.stage_library(Path("pre"), False), Path("pre.metallib"))
            self.assertEqual([call.args[0][:2] for call in run.call_args_list],
                             [["xcrun", "metal"], ["xcrun", "metallib"]])

    def test_export_relocates_lite_and_validates_shader_assets(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            graph = root / "graph"
            graph.mkdir()
            init = root / "data.bin"
            init.write_bytes(b"model")
            source = graph / "test.metal"
            source.write_bytes(b"shader")
            entry = {"library": source.name, "library_sha256": hashlib.sha256(b"shader").hexdigest()}
            manifest = dict(key="graph", version="4.1.2", order=["pre"], initializer=str(init),
                            initializer_sha256=hashlib.sha256(b"model").hexdigest(),
                            kernels=dict.fromkeys(("pre", "ae", "ae_finalize", "rcas"), entry))
            path = graph / "bindings.json"
            path.write_text(json.dumps(manifest))
            dest = root / "export"
            dest.mkdir()
            export_graph(path, dest)
            self.assertEqual((dest / "graph/initializer.bin").read_bytes(), b"model")
            self.assertNotIn(folder, (dest / "graph/bindings.json").read_text())
            source.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Stale shader"):
                export_graph(path, dest / "graph")

    def test_variant(self):
        self.assertEqual(variant("1,1,0,3,0"), (1, 1, 0, 3, 0))
