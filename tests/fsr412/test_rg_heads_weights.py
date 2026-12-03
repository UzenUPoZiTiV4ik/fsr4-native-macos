# SPDX-License-Identifier: MIT
"""Independent CT2D oracles: AMD's translated Lite POST and the Full HLSL."""

import json
import math
import random
import re
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.fsr412.rg_heads_weights import pack_fsr411_heads, pack_lite_heads, write_heads_table


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "build/fsr412_model"


def int8x4(word):
    return struct.unpack("<4b", struct.pack("<I", word & 0xffffffff))


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def lite_rows(source):
    """Decode the POST's byte address arithmetic and its signed dot operands."""
    table, literals = re.search(r"uint, 128> (\w+) = [^\n]+?\(\{(.*?)\}\);", source).groups()
    words = [int(v) for v in re.findall(r"(\d+)u", literals)]
    assert len(words) == 128
    base, x_stride, phases, y_stride = re.search(
        r"uint (\w+) = \((\d+)u \* uint\((\w+)\[\w+\]\.x\)\) \+ \((\d+)u \* uint\(\3\[\w+\]\.y\)\)", source
    ).groups()
    assert f"{phases} = spvUnsafeArray<int2, 4>({{ int2(0), int2(1, 0), int2(0, 1), int2(1) }})" in source
    seeds = list(re.finditer(r"= int4\(([-\d, ]+)\);\s*(\w+) = " + base + r"(?: \+ (\d+)u)?;", source))
    assert len(seeds) == 2
    recurrent = re.search(r"rw_recurrent_0.write\(half4\((\w+)\[0\]", source)[1]
    rows = {}
    for i, seed in enumerate(seeds):
        body = source[seed.end():seeds[i + 1].start() if i + 1 < len(seeds) else len(source)]
        is_recurrent = re.search(rf"{recurrent}\[\w+\] = float4\(1.0\) / .*exp\(", body) is not None
        bias = [int(s) for s in seed[1].split(",")]
        address = int(seed[3] or 0)
        # Each of the four one-iteration loops updates one named vector component.
        dots = re.findall(r"uint (\w+) = (\w+) >> 2u;\s*int4 [^;]+;\s*\w+\.([xyzw]) = (reduce_add[^;]+);", body)
        assert len(dots) == 4 and dots[0][1] == seed[2]
        for index, pointer, component, expr in dots:
            lane = "xyzw".index(component)
            operands = re.findall(r"as_type<char4>\((\w+)\)\) \* int4\(as_type<char4>\(" + table
                                  + r"\[" + index + r"(?: \+ (\d+)u)?\]", expr)
            assert len(operands) == 4
            # The four packed residual words are defined in increasing scratch-address order.
            inputs = sorted((name for name, _ in operands), key=lambda name: source.index(f"uint {name} ="))
            for pk in range(4):
                phase = (pk % 2) * int(x_stride) + (pk // 2) * int(y_stride)
                first_word = (phase + address) >> 2
                by_input = {name: words[first_word + int(offset or 0)] for name, offset in operands}
                rows[pk, lane if is_recurrent else lane + 4] = (bias[lane], [by_input[name] for name in inputs])
            address += int(re.search(rf"{pointer} \+= (\d+)u;", body)[1])
    assert len(rows) == 32
    return rows


def full_rows(directory):
    tables = (directory / "post_rev_411_tables.hlsli").read_text()
    shader = (directory / "post_rev_411.hlsl").read_text()

    def literals(name):
        body = re.search(rf"{name}\[\d+\] = \{{([^}}]+)\}}", tables)[1]
        return list(map(int, re.findall(r"-?\d+", body)))

    words = literals("CT2D_W")
    seeds = literals("CT2D_S")
    phase_stride, ch_stride = map(int, re.search(r"int b = \(pk \* (\d+) \+ ch2 \* (\d+)\)", shader).groups())
    bias_stride = int(re.search(r"ct\[ch\] = CT2D_S\[pk \* (\d+) \+ ch\]", shader)[1])
    terms = re.findall(r"dot4add_i8packed\(CT2D_W\[b(?: \+ (\d+))?\], packedVss\[(\d+)\]", shader)
    assert len(terms) == 4
    channels = []
    for output in ("rec", "filt"):
        vector = re.search(rf"float4 {output} = float4\(([^;]+)\) \*", shader)[1]
        channels.extend(map(int, re.findall(r"ct\[(\d+)\]", vector)))
    rows = {}
    for pk in range(4):
        for ch, native in enumerate(channels):
            base = pk * phase_stride + native * ch_stride
            by_input = {int(idx): words[base + int(offset or 0)] for offset, idx in terms}
            rows[pk, ch] = (seeds[pk * bias_stride + native], [by_input[i] for i in range(4)])
    return rows


class ReducedGridHeads(unittest.TestCase):
    def check_table(self, blob, rows, divisor):
        self.assertEqual(len(blob), 2192)
        self.assertEqual(blob[2176:], struct.pack("<f12x", math.log2(math.e) / divisor))
        rng = random.Random(411412)
        packed_inputs = [[rng.getrandbits(32) for _ in range(4)] for _ in range(8)]
        packed_inputs.extend([[word] * 4 for word in (0, 0x80808080, 0x7f7f7f7f)])
        for pk in range(4):
            for ch in range(8):
                index = pk * 8 + ch
                seed, words = rows[pk, ch]
                expected = [int8x4(word) for word in words]
                bias, = struct.unpack_from("<i", blob, 2048 + 4 * index)
                vectors = list(struct.iter_unpack("<4f", blob[64 * index:64 * (index + 1)]))
                self.assertEqual(bias, seed)
                self.assertEqual(vectors, expected)
                self.assertLess(abs(bias) + sum(128 * abs(w) for v in vectors for w in v), 2**24)
                for packed in packed_inputs:
                    integer = seed
                    floating = f32(bias)
                    for word, native, widened in zip(packed, expected, vectors):
                        value = int8x4(word)
                        integer += sum(a * b for a, b in zip(value, native))
                        floating = f32(floating + f32(sum(a * b for a, b in zip(value, widened))))
                    self.assertEqual(floating, integer, (pk, ch, packed))

    def test_lite_post_variants(self):
        catalog = json.loads((ROOT / "tools/fsr412/shader_catalog.json").read_text())["shaders"]
        presets = set()
        for entry in catalog:
            if entry["stage"] != "post":
                continue
            preset = entry["preset"]
            suffix = "-ultraperformance" if preset == "ultraperformance" else ""
            with self.subTest(preset=preset, shader=entry["sha256"]):
                source = (MODEL / "lite-shaders" / (entry["sha256"] + ".metal")).read_text()
                blob = pack_lite_heads((MODEL / f"initializers-lite{suffix}.bin").read_bytes())
                self.check_table(blob, lite_rows(source), 1024)
            presets.add(preset)
        self.assertEqual(presets, {"normal", "ultraperformance"})

    def test_full_post_variants(self):
        for family in ("shaders", "ultraperformance"):
            with self.subTest(family=family):
                directory = ROOT / "third_party/fsr411" / family / "reimpl411"
                blob = pack_fsr411_heads(directory / "post_rev_411_tables.hlsli")
                self.check_table(blob, full_rows(directory), 2048)

    def test_write_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = set()
            for model in ("lite", "full"):
                for preset in ("normal", "ultraperformance"):
                    path = write_heads_table(model, preset, Path(tmp) / model / preset)
                    outputs.add(path.read_bytes())
            self.assertEqual(len(outputs), 4)
            self.assertTrue(all(len(blob) == 2192 for blob in outputs))
        with self.assertRaises(ValueError):
            pack_lite_heads(b"")

    def test_metal23_compiles_without_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            air = Path(tmp) / "rg_test.air"
            command = ["xcrun", "metal", "-std=macos-metal2.3", "-O3", "-Wall", "-Wextra", "-c",
                       "src/fsr41x/shaders/fsr41x_reduced_grid.metal", "-o", str(air)]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            diagnostics = result.stdout + result.stderr
            self.assertEqual(result.returncode, 0, diagnostics)
            self.assertNotIn("warning:", diagnostics.lower())
            self.assertGreater(air.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
