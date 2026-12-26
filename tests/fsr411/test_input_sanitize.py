"""Input colour and history guards on the generated FSR 4.1.1 sources."""

from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
try:
    from fsr411 import input_sanitize as guard
    from fsr411.autoexposure import split_autoexposure
    from fsr411.compile_fsr411 import external_post_cnb, portability_source
    from fsr411.lossy_shaders import apply_lossy_post
    from fsr411.post_mpp import projection_placeholder
    from fsr411.post_optimization import (apply_post_adaptive_color_fill, apply_post_dense_color_fill,
                                          apply_post_direct_output, apply_post_optimization)
    from fsr411.pre_optimization import select_depth_values, tile_depth_reads
finally:
    sys.path.pop(0)


ROOT = Path(__file__).resolve().parents[2]
SHADERS = ROOT / "third_party/fsr411"
INCLUDE = SHADERS / "shaders/reimpl411/mlsr_optimized_includes.hlsli"
AUTOEXPOSURE = SHADERS / "shaders/ae_411_ours/ae_ours.hlsl"
SANITIZE_DEFINITION = "float3 Fsr411SanitizeColor(float3 color)"
POST_CALL = "ApplyMuLaw411(r_input_color["


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def posts():
    for tier, folder in ((1080, "reimpl411"), (2160, "reimpl2160"), (4320, "reimpl4320")):
        for preset in ("shaders", "ultraperformance"):
            path = next((SHADERS / preset / folder).glob("post_rev_411*.hlsl"))
            yield tier, preset, path.read_text()


class PolicyTests(unittest.TestCase):
    def test_one_unsigned_compare_separates_valid_input(self):
        self.assertEqual(bits(65000.0), 0x477DE800)
        self.assertEqual(bits(float("inf")), 0x7F800000)
        for constant in ("0x477DE800u", "0x7F800000u"):
            self.assertIn(constant, guard.HELPERS)
        for value in (0.0, 1e-30, 0.18, 1.0, 64000.0, 65000.0):
            self.assertLessEqual(bits(value), 0x477DE800)
        # Finite spikes clamp; they stay below the infinity pattern.
        for value in (65000.5, 65504.0, 3e38):
            self.assertGreater(bits(value), 0x477DE800)
            self.assertLess(bits(value), 0x7F800000)
        # NaN, infinities and every negative value, including -0, become 0.
        for value in (float("inf"), float("nan"), -0.0, -1e-30, -1.0, float("-inf")):
            self.assertGreaterEqual(bits(value), 0x7F800000)

    def test_history_guard_tests_only_the_exponent(self):
        for value in (0.0, -0.0, -0.08, 1e-30, 2.5, -65504.0, 3e38):
            self.assertNotEqual(bits(value) & 0x7F800000, 0x7F800000)
        for value in (float("inf"), float("-inf"), float("nan")):
            self.assertEqual(bits(value) & 0x7F800000, 0x7F800000)


class EntryPointTests(unittest.TestCase):
    def test_pre_load_is_the_only_change_and_is_idempotent(self):
        source = INCLUDE.read_text()
        changed = guard.sanitize_color_inputs(source)
        self.assertEqual(changed.replace(guard.HELPERS, "", 1).replace(guard.PRE_AFTER, guard.PRE_BEFORE), source)
        self.assertEqual(guard.sanitize_color_inputs(changed), changed)
        self.assertLess(changed.index(SANITIZE_DEFINITION), changed.index(guard.PRE_SIGNATURE))
        for text in (source, tile_depth_reads(select_depth_values(source))):
            generated = portability_source(text, keep_unroll=True)
            self.assertEqual(generated.count(guard.PRE_AFTER), 1)
            self.assertNotIn(guard.PRE_BEFORE, generated)
            self.assertEqual(generated.count(SANITIZE_DEFINITION), 1)

    def test_autoexposure_load_is_guarded_in_both_dispatches(self):
        source = AUTOEXPOSURE.read_text()
        changed = guard.sanitize_color_inputs(source)
        self.assertEqual(changed.replace(guard.HELPERS, "", 1).replace(guard.AE_AFTER, guard.AE_BEFORE), source)
        shaders = split_autoexposure(source)
        self.assertEqual(len(shaders), 2)
        for text in shaders.values():
            generated = portability_source(text)
            self.assertEqual(generated.count(guard.AE_AFTER), 1)
            self.assertNotIn(guard.AE_BEFORE, generated)
            self.assertEqual(guard.sanitize_color_inputs(generated), generated)

    def test_post_guards_the_definition_and_the_history_store(self):
        count = 0
        for tier, preset, source in posts():
            with self.subTest(tier=tier, preset=preset):
                changed = guard.sanitize_color_inputs(source)
                restored = (changed.replace(guard.HELPERS, "", 1)
                            .replace(guard.POST_GUARD, "", 1)
                            .replace(guard.HISTORY_AFTER, guard.HISTORY_BEFORE))
                self.assertEqual(restored, source)
                # The guard is the first statement of ApplyMuLaw411's body.
                body = changed.index("{", changed.index(guard.POST_SIGNATURE))
                self.assertEqual(changed[body:].split("\n")[1] + "\n", guard.POST_GUARD)
                self.assertEqual(guard.sanitize_color_inputs(changed), changed)
                # Call sites stay verbatim for the derived POST variants.
                self.assertEqual(changed.count(POST_CALL), source.count(POST_CALL))
                count += 1
        self.assertEqual(count, 6)

    def test_generated_and_derived_posts_keep_both_guards(self):
        for tier, preset, source in posts():
            cached = external_post_cnb(source, tier)
            for profile in ("exact", "lossy"):
                with self.subTest(tier=tier, preset=preset, profile=profile):
                    post = apply_post_optimization(cached if profile == "exact" else apply_lossy_post(cached, tier))
                    generated = portability_source(post, keep_unroll=True)
                    texts = [generated]
                    if profile == "exact" and preset == "shaders":
                        # compile_fsr411 derives these from the written POST.
                        adaptive = apply_post_adaptive_color_fill(generated)
                        texts += [apply_post_dense_color_fill(generated), apply_post_direct_output(adaptive),
                                  projection_placeholder(adaptive)]
                    for text in texts:
                        self.assertEqual(text.count(guard.POST_GUARD), 1)
                        self.assertEqual(text.count(guard.HISTORY_AFTER), 1)
                        self.assertNotIn(guard.HISTORY_BEFORE, text)
                        self.assertEqual(text.count(SANITIZE_DEFINITION), 1)
                        self.assertIn(POST_CALL, text)
                        self.assertEqual(guard.sanitize_color_inputs(text), text)


class FailClosedTests(unittest.TestCase):
    def test_sources_without_colour_are_unchanged(self):
        for text in ("", "float gain = pow(exposure, 2.0);\n",
                     "Texture2D<float3> r_input_color : register(t3);\n",
                     "RWTexture2D<float3> rw_history_color : register(u1);\n"):
            self.assertEqual(guard.sanitize_color_inputs(text), text)

    def test_unguarded_reads_are_rejected(self):
        for text in ("float3 c = r_input_color[p];\n",
                     "float3 c = r_input_color.Load(int3(p, 0));\n",
                     # A call site alone is not a guard: the definition must be present.
                     "float3 c = ApplyMuLaw411(r_input_color[p], exposure);\n"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "unguarded"):
                    guard.sanitize_color_inputs(text)

    def test_unknown_entry_point_shapes_are_rejected(self):
        include = INCLUDE.read_text()
        post = next((SHADERS / "shaders/reimpl411").glob("post_rev_411*.hlsl")).read_text()
        guarded = guard.sanitize_color_inputs(post)
        for text in (include.replace(guard.PRE_BEFORE, "float3 inputColor = r_input_color[iPxPos].bgr;"),
                     # A second guard, or a definition with another signature.
                     guarded.replace(guard.POST_GUARD, guard.POST_GUARD + guard.POST_GUARD),
                     post.replace(guard.POST_SIGNATURE, "float3 ApplyMuLaw411(float3 x, float exposure, float bias)"),
                     post.replace(guard.HISTORY_BEFORE, "rw_history_color[tid] = up;"),
                     post.replace(guard.HISTORY_BEFORE, guard.HISTORY_BEFORE + "\n        rw_history_color[tid] = res;")):
            with self.subTest(text=text[-80:]):
                with self.assertRaises(ValueError):
                    guard.sanitize_color_inputs(text)


if __name__ == "__main__":
    unittest.main()
