import hashlib
from contextlib import ExitStack
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


nrx = module("anr_nrx_test", "tools/anr/anr_nrx.py")
prepare = module("anr_prepare_test", "tools/anr/prepare.py")
manifest = module("anr_manifest_test", "tools/anr/manifest.py")
installer = module("anr_installer_test", "tools/crossover/crossover_fsr4.py")
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    from tools.anr import verify_oracle


class AnrTest(unittest.TestCase):
    def test_final_trust_specialization_uses_fast_math(self):
        opt = prepare.opt_final_trust
        key = opt._PREFIX + "tex_pq10_low_r32"
        fields = "\n".join(f"    device Buffer* m_{i} [[id({i})]];" for i in range(12))
        body = "\n".join((
            ") {", "    threadgroup spvUnsafeArray<uint, 8> _7;", "    if (_184)", "    int _300;",
            "        float2 _399;", "        float2 _672 = 0;", "        float _949;",
            "        float _951 = 0;", "        float _1038;", "        float2 _1043 = 0;",
            "_1205 = false;", opt._BARRIER, opt._BARRIER,
            "    float value = precise::max(precise::tanh(v), 1.0f);", "}",
        ))
        source = fields + "\nkernel void k(" + body
        with patch.dict(opt._KERNEL_HASHES, {key: hashlib.sha256(body.encode()).hexdigest()}):
            result = opt.optimize_final_trust_msl(key, source)
        self.assertIn("MotionTap taps[4]", result)
        self.assertIn("fast::max(2.0f * bound, 64.0f)", result)
        self.assertIn("fast::max(fast::tanh(v), 1.0f)", result)

    def test_pair_inputs_specialization_uses_fast_math(self):
        opt = prepare.opt_msl
        body = "\n".join((
            "float _470 = 0;", "float3 _540 = 0;", "float _547 = 0;", "float3 _625 = 0;",
            "        uint _890;", "        if (_204 < 4u)", "            float4 _959;",
            "            bool _1004;", "        uint _1039 = 0;", "        uint _1046 = 0;",
            "            uint _1223;", "            _1174 = 0;", "        float2 _1188 = 0;",
            "        break;", "    precise::tanh(value);", "}",
        ))
        reflection = {"entryPoints": [{"threadGroupSize": [16, 16, 1]}]}
        with patch.object(opt, "PAIR_INPUTS", hashlib.sha256(body.encode()).hexdigest()):
            result = opt.optimize("kernel void k() {" + body, reflection)
        self.assertIn("float means[21]", result)
        self.assertIn("fast::tanh(value)", result)

    def test_shader_compiler_flags_and_oracle_rewrites(self):
        source = """struct spvDescriptorSetBuffer0 {};
kernel void k(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]]) {
    threadgroup spvUnsafeArray<float2, 2752> _3;
    threadgroup spvUnsafeArray<float, 2752> _5;
    atomic_store_explicit((threadgroup atomic_float*)&slot, 0.0f, memory_order_relaxed);
}
"""
        def run(command, **kwargs):
            if command[0] == "spirv-cross":
                Path(command[-1]).write_text(source)

        cases = (
            (False, "conv_mf.slang:conv_packed_m1", False),
            (False, "fg.slang:phase_gather_sil_pd", True),
            (True, "conv_mf.slang:conv_packed_m1", True),
        )
        for oracle, kernel_key, expect_strict in cases:
            with self.subTest(oracle=oracle, kernel_key=kernel_key), tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                root = Path(directory)
                stack.enter_context(patch.object(prepare.subprocess, "check_output", return_value="{}"))
                runner = stack.enter_context(patch.object(prepare.subprocess, "run", side_effect=run))
                passes = []
                for owner, name in ((prepare, "strip_optnone_msl"), (prepare.opt_final_trust, "optimize_final_trust_msl"),
                                    (prepare.opt_gather, "optimize_gather_msl"), (prepare.opt_msl, "optimize")):
                    passes.append(stack.enter_context(patch.object(owner, name, wraps=getattr(owner, name))))
                reflection = {"parameters": [], "entryPoints": [{"threadGroupSize": [1, 1, 1]}]}
                prepare.translate_spv_kernel(b"fixture", reflection, "k", root, kernel_key=kernel_key, unoptimized=oracle, compiler="metal")
                cross, metal = [call.args[0] for call in runner.call_args_list]
                self.assertEqual("--msl-no-readwrite-texture-fences" in cross, not oracle)
                self.assertEqual("-fno-fast-math" in metal, expect_strict)
                self.assertIn("-O2" if oracle else "-O3", metal)
                compiled = (root / "k.metal").read_text()
                self.assertIn("PushPullTailVec2 _3_acc", compiled)
                self.assertIn("(slot = 0.0f)", compiled)
                self.assertTrue(all(transform.called == (not oracle) for transform in passes))

    def test_oracle_flag_selects_v20_reference(self):
        with patch("sys.argv", ["prepare.py", "--addon", "addon.zip", "--output", "oracle", "--oracle"]), \
             patch.object(prepare, "prepare_v20", return_value={}) as prepare_v20, patch("builtins.print"):
            prepare.main()
        prepare_v20.assert_called_once_with(Path("addon.zip"), Path("oracle"), "packed", unoptimized=True)

    def test_prepare_v20_oracle_has_no_mpp_library(self):
        key = "conv_mf.slang:conv_packed_m1"
        variant = {
            "guards": [], "exprs": [], "buffers": {}, "inputs": {}, "output": "output", "swaps": [],
            "stages": {"pair": [{"op": "dispatch", "kernel": key, "label": "conv", "groups": [1, 1, 1],
                                 "threads": [64, 2, 1], "uniforms": {}, "buffers": {}}]},
        }
        program = {"version": 3, "checkpoint_id": prepare.V20_CHECKPOINTS["packed"], "family": "test", "path": "packed",
                   "phases": [], "sizes": {}, "variants": [variant]}
        prefix = "conv_mf/conv_mf.slang.conv_packed_m1"

        def read_pack(path, expected):
            if path.parent.name == "kernels":
                return {prefix + ".json": "{}", prefix + ".spv": b"fixture"}
            if path.parent.name == "kernels-portable":
                return {}
            return {"program.json": json.dumps(program), "weights.bin": b"weights"}

        def compile_shader(command, **kwargs):
            Path(command[-1]).write_bytes(b"compiled fixture")
            return prepare.subprocess.CompletedProcess(command, 0)

        for oracle in (False, True):
            with self.subTest(oracle=oracle), tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                root = Path(directory)
                stack.enter_context(patch.object(prepare.shutil, "which", return_value="spirv-cross"))
                stack.enter_context(patch.object(prepare, "resolve_v20_dlssg_root", return_value=root))
                stack.enter_context(patch.object(prepare, "read_pack", side_effect=read_pack))
                stack.enter_context(patch.object(prepare, "metal_tools", return_value=("metal", "metallib")))
                translation = stack.enter_context(patch.object(prepare, "translate_spv_kernel",
                                                               return_value=(root / "k0.air", {"entry": "k0"}, {})))
                run = stack.enter_context(patch.object(prepare.subprocess, "run", side_effect=compile_shader))
                output = root / "runtime"
                prepare.prepare_v20(root, output, unoptimized=oracle)
                result = json.loads((output / "manifest.json").read_text())
                self.assertEqual(result["oracle"], oracle)
                self.assertEqual(translation.call_args.kwargs["unoptimized"], oracle)
                self.assertEqual("metallib_mpp" in result, not oracle)
                commands = [call.args[0] for call in run.call_args_list if call.args[0][0] == "metal"]
                if oracle:
                    self.assertFalse(commands)
                else:
                    self.assertEqual(commands[0][:3], ["metal", "-std=metal4.0", "-O3"])
                    self.assertNotIn("-fno-fast-math", commands[0])

    def test_oracle_metrics_ignore_alpha_and_gate_both_tails_and_psnr(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "reference"
            candidate = Path(directory) / "candidate"
            reference.write_bytes(struct.pack("<II", 3 << 30, 0))
            candidate.write_bytes(struct.pack("<II", 0, 3 << 30))
            exact = verify_oracle.rgb10_metrics(reference, candidate, 2)
            self.assertEqual(exact["psnr_rgb10_db"], "infinity")
            self.assertTrue(verify_oracle.passes_gate(exact))
            candidate.write_bytes(struct.pack("<II", 1 | (2 << 10) | (4 << 20), 5))
            metrics = verify_oracle.rgb10_metrics(reference, candidate, 2)
            self.assertAlmostEqual(metrics["psnr_rgb10_db"], 10 * math.log10(1023**2 * 6 / 46))
            self.assertEqual(metrics["max_abs_q10"], 5)
            self.assertEqual(metrics["pct_gt_1q"], 50)
            self.assertAlmostEqual(metrics["pct_gt_4q"], 100 / 6)
            self.assertFalse(verify_oracle.passes_gate(metrics))
        self.assertTrue(verify_oracle.passes_gate({"psnr_rgb10_db": 82.0, "max_abs_q10": 8}))
        self.assertFalse(verify_oracle.passes_gate({"psnr_rgb10_db": 99.0, "max_abs_q10": 9}))

    def test_unstable_oracle_cannot_certify_identical_candidate(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            oracle = root / "oracle"
            candidate = root / "candidate"
            calls = []

            def replay(runtime, inputs, output, phase, width, height, mpp):
                calls.append((runtime, phase, mpp))
                output.mkdir()
                code = 40 if output.name == "repeat-0" else 0
                (output / "out.bin").write_bytes(struct.pack("<I", code))
                return {"device": "fixture", "mpp_active": mpp, "gpu_median_ms": 1.25}

            data = {"backend": "packed", "sizes": {"min": [1, 1], "max": [1, 1]}}
            stack.enter_context(patch.object(verify_oracle, "REPLAY", Path(__file__)))
            stack.enter_context(patch.object(verify_oracle, "load_manifest", return_value=data))
            stack.enter_context(patch.object(verify_oracle, "get_oracle", return_value=oracle))
            stack.enter_context(patch.object(verify_oracle, "generate_inputs"))
            stack.enter_context(patch.object(verify_oracle, "mpp_runtime", return_value=(candidate, None)))
            stack.enter_context(patch.object(verify_oracle, "replay", side_effect=replay))
            result = verify_oracle.verify(root / "addon.zip", candidate, width=1, height=1)
            self.assertFalse(result["passed"])
            self.assertFalse(result["oracle_repeatability"][0]["passed"])
            self.assertTrue(all(test["passed"] for test in result["tests"]))
            self.assertEqual(len(result["tests"]), 2 * len(verify_oracle.DEFAULT_PHASES))
            self.assertEqual(sum(mpp for _, _, mpp in calls), len(verify_oracle.DEFAULT_PHASES))

    def test_metal_tools_skip_stale_xcode_stub(self):
        from subprocess import CompletedProcess
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("stub", "actual"):
                (root / name).mkdir()
                for tool in ("metal", "metallib"):
                    (root / name / tool).touch()

            def run(command, **kwargs):
                if command[0] == "/usr/bin/xcrun":
                    folder = "actual" if "--no-cache" in command else "stub"
                    return CompletedProcess(command, 0, str(root / folder / command[-1]), "")
                if command[0] == str(root / "stub/metal"):
                    return CompletedProcess(command, 1, "", "missing Metal Toolchain")
                return CompletedProcess(command, 0, "Apple metal version 32023", "")

            with patch.object(prepare.subprocess, "run", side_effect=run):
                self.assertEqual(prepare.metal_tools(), (str(root / "actual/metal"), str(root / "actual/metallib")))

    def test_fuse_mpp_rejects_unsupported_dispatches(self):
        values = {16: 32, 20: 16, 24: 1, 28: 1, 40: 4, 44: 1, 96: 16}
        fields = {str(offset): (offset, 0) for offset in values}
        stage = {
            "kernel": prepare.CONV_FUSE_KEY,
            "threads": [64, 4, 1],
            "groups": [3, 5, 2],
            "uniforms": {str(offset): value for offset, value in values.items()},
        }
        programs = {"pq10": {"variants": [{"stages": {"pair": [stage]}}]}}
        self.assertTrue(prepare.supports_fuse_mpp(programs, fields))
        for offset in values:
            with self.subTest(offset=offset), patch.dict(stage["uniforms"], {str(offset): {"x": 1}}):
                self.assertFalse(prepare.supports_fuse_mpp(programs, fields))
        with patch.dict(stage, threads=[64, 2, 1]):
            self.assertFalse(prepare.supports_fuse_mpp(programs, fields))
        with patch.dict(stage, groups=[3, 5, 3]):
            self.assertFalse(prepare.supports_fuse_mpp(programs, fields))

    def pack(self, members):
        try:
            import zstandard
        except ImportError:
            self.skipTest("optional zstandard not installed")
        payload = b"".join(data for _, data in members)
        directory = struct.pack("<I", len(members))
        offset = 0
        for name, data in members:
            directory += struct.pack("<I", len(name)) + name + struct.pack("<QQ", offset, len(data))
            offset += len(data)
        compressed = zstandard.ZstdCompressor().compress(directory + payload)
        wrapper = b"NRX1" + struct.pack("<IQ", 2, 17) + compressed
        # XOR stream is symmetric; re-use only the independently reconstructed
        # public mask primitive, not the archive parser under test.
        _, masked = nrx.unmask(wrapper)
        return wrapper[:16] + masked

    def test_nrx_parse_and_export_never_overwrites(self):
        data = self.pack([(b"program.json", b'{"family":"fixture"}'), (b"weights.bin", b"weights")])
        kind, files = nrx.decode(data)
        self.assertEqual(kind, 2)
        self.assertEqual(files, {"program.json": b'{"family":"fixture"}', "weights.bin": b"weights"})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "pack.nrx"
            source.write_bytes(data)
            output = root / "output"
            report = nrx.inspect(source, output)
            self.assertFalse(report["runtime_executed"])
            self.assertEqual((output / "weights.bin").read_bytes(), b"weights")
            with self.assertRaises(FileExistsError):
                nrx.inspect(source, output)
            self.assertEqual(source.read_bytes(), data)

    def test_nrx_names_and_duplicate_rejected(self):
        for name in (b"../escape", b"/absolute", b"a\\b", b"a//b", b"nrx-inspection.json"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "unsafe"):
                nrx.decode(self.pack([(name, b"fixture")]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            nrx.decode(self.pack([(b"A", b"a"), (b"a", b"b")]))

    def test_nrx_truncated_invalid_magic_and_budget(self):
        for data in (b"", b"NRX1", b"not an asset"):
            with self.assertRaises(ValueError):
                nrx.decode(data)
        data = self.pack([(b"a", b"payload")])
        with patch.object(nrx, "MAX_BYTES", 16), self.assertRaisesRegex(ValueError, "large"):
            nrx.decode(data)

    def test_uniform_abi_typed_offsets_and_unused_names(self):
        reflection = {"parameters": [
            {"name": "w", "binding": {"kind": "uniform", "offset": 4, "size": 4}, "type": {"scalarType": "uint32"}},
            {"name": "scale", "binding": {"kind": "uniform", "offset": 12, "size": 4}, "type": {"scalarType": "float32"}},
        ]}
        data = prepare.uniform_bytes(reflection, {"w": 4, "scale": .5, "shared_unused": 13})
        self.assertEqual(struct.unpack_from("<I", data, 4)[0], 4)
        self.assertEqual(struct.unpack_from("<f", data, 12)[0], .5)
        for invalid in (-1, .1, 1 << 32, float("inf")):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                prepare.uniform_bytes(reflection, {"w": invalid})

    def test_preparation_refuses_unknown_release_before_gpu_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pack.nrx"
            path.write_bytes(b"fake runtime")
            with self.assertRaisesRegex(ValueError, "identity"):
                prepare.read_pack(path, "0" * 64)

    def test_missing_runtime_and_unsafe_asset_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "prepared ANR"):
                manifest.validate_runtime(root)
            for name in ("../escape", "/absolute", "a//b", "a\\b"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "unsafe"):
                    manifest.regular(root, name)

    def test_installer_rejects_without_touching_bottle(self):
        with patch("sys.argv", ["crossover_fsr4.py", "install", "--frame-generation", "anr"]), \
             patch.dict("os.environ", {}, clear=True), patch.object(installer, "conf_set") as config, \
             patch.object(installer, "build_hook") as build, self.assertRaisesRegex(SystemExit, "requires --anr-runtime"):
            installer.main()
        config.assert_not_called()
        build.assert_not_called()

    def test_installer_checks_anr_at_startup_not_only_metalfx(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            root=Path(temporary);dist=root/"dist";dist.mkdir()
            calls=[]
            def fake_run(command, **kwargs):
                name=Path(command[2]).name
                calls.append((name,kwargs["env"]))
                if name=="smoke":
                    (dist/"hook.log").write_text("SR native passthrough: original methods retained\n")
                elif name=="dlopen_test":
                    (dist/"hook.log").write_text("loaded pid=1\n")
                return ""
            stack.enter_context(patch.dict("os.environ",{},clear=True))
            stack.enter_context(patch("sys.argv",["crossover_fsr4.py","install","--no-bottle",
                "--frame-generation","anr","--anr-runtime",str(root/"runtime")]))
            mocks={"ROOT":root,"DIST":dist,"run":fake_run}
            for name,value in mocks.items():stack.enter_context(patch.object(installer,name,value))
            returns={"validate_anr_runtime":root/"runtime","find_framework":root/"D3DMetal.framework",
                "framework_mode":"redirect","build_hook":dist/"hook.dylib","copy_framework":dist/"D3DMetal",
                "build_smoke":dist/"smoke","build_dlopen":dist/"dlopen_test","build_live":dist/"live_test",
                "build_reference":dist/"reference.bin","build_panel_app":dist/"Panel.app"}
            for name,value in returns.items():stack.enter_context(patch.object(installer,name,return_value=value))
            installer.main()
            self.assertEqual([name for name,_ in calls],["smoke","dlopen_test","live_test"])
            for _,env in calls:
                self.assertEqual(env["FSR4_FG"],"anr")
                self.assertEqual(env["FSR4_ANR_RUNTIME"],str(root/"runtime"))
                self.assertEqual(env["FSR4_FG_SETTINGS"],"none")
                self.assertEqual(env["FSR4_ANR_STATUS_DISABLED"],"1")

    def test_fg_switch_has_no_upscaler_profile_change(self):
        with patch("sys.argv", ["crossover_fsr4.py", "frame-generation", "metalfx", "--bottle", "Games"]), \
             patch.object(installer, "resolve_bottle", return_value=Path("/fixture/config")), \
             patch.object(installer, "conf_set") as config, patch.object(installer, "select_panel_profile") as profile, \
             patch.object(installer, "select_frame_generation") as fg:
            installer.main()
        self.assertEqual(config.call_args.args[1], {"FSR4_FG": "metalfx"})
        profile.assert_not_called()
        fg.assert_called_once_with("metalfx")

    def test_fg_file_keeps_sr_settings_and_rejects_unknown_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            panel = root / "panel.conf"
            original = "sharpness=0.200\nrcas=0\nprofile=int8-lite-lossy\n"
            panel.write_text(original)
            with patch.object(installer, "DIST", root):
                installer.select_frame_generation("anr")
                self.assertEqual((root / "fg-settings.conf").read_text(), "schema=fsr4.fg.settings.v1\nmode=anr\n")
                installer.select_frame_generation("anr3x")
                self.assertEqual((root / "fg-settings.conf").read_text(), "schema=fsr4.fg.settings.v1\nmode=anr3x\n")
                installer.select_frame_generation("metalfx")
                self.assertIn("mode=metalfx", (root / "fg-settings.conf").read_text())
                self.assertIn("mode=anr", (root / "backups/fg-settings.conf").read_text())
                with self.assertRaises(ValueError):
                    installer.select_frame_generation("other")
            self.assertEqual(panel.read_text(), original)

    def test_installer_rejects_anr3x_without_runtime(self):
        with patch("sys.argv", ["crossover_fsr4.py", "install", "--frame-generation", "anr3x"]), \
             patch.dict("os.environ", {}, clear=True), patch.object(installer, "conf_set") as config, \
             patch.object(installer, "build_hook") as build, self.assertRaisesRegex(SystemExit, "requires --anr-runtime"):
            installer.main()
        config.assert_not_called()
        build.assert_not_called()

    def test_fg_preserves_existing_sharpness_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / "previous"
            source = old / "dist/crossover/panel.conf"
            source.parent.mkdir(parents=True)
            source.write_text("sharpness=0.200\nrcas=0\nprofile=exact-fast\n")
            new = root / "new"
            new.mkdir()
            config = root / "bottle.conf"
            config.write_text('"FSR4_ROOT" = "' + str(old) + '"\n')
            with patch.object(installer, "DIST", new), patch.object(installer, "ROOT", new):
                installer.preserve_panel_preferences(config)
            self.assertEqual((new / "panel.conf").read_text(), source.read_text())
            self.assertEqual(source.read_text(), "sharpness=0.200\nrcas=0\nprofile=exact-fast\n")

    def test_packed_source_identities_are_separate_but_model_is_same(self):
        self.assertEqual(set(prepare.PACKED_PROGRAMS), set(prepare.PROGRAM_PACKS))
        for size in prepare.PROGRAM_PACKS:
            self.assertNotEqual(prepare.PACKED_PROGRAMS[size], prepare.PROGRAM_PACKS[size])

    def test_source_package_leaves_out_proprietary_anr_data(self):
        package = module("anr_package_test", "tools/crossover/package_release.py")
        for path in ("build/anr_runtime_1080p/weights.bin", "build/anr_runtime_1080p/kernels/k1/kernel.metallib",
                     "build/anr_reference_buffers/b14.bin"):
            self.assertFalse(package.included(path))
        self.assertTrue(package.included("tests/anr/anr_live_test.mm"))
        self.assertTrue(package.included("tests/anr/anr_ui_test.mm"))
        self.assertTrue(package.included("tests/anr/anr_motion_test.mm"))
        self.assertTrue(package.included("src/anr/anr_runtime.mm"))


if __name__ == "__main__":
    unittest.main()
