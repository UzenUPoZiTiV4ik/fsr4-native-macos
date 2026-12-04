#!/usr/bin/env python3
"""Gate optimized ANR PQ10 against the same V.B20 SPIR-V graph on the same GPU.

Requires a built build/anr_tools/anr_replay. All frames, outputs and (unless
--oracle-cache is supplied) the reference runtime live in a temporary directory.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

if __package__:
    from . import manifest, prepare
else:
    import manifest
    import prepare


REPLAY = prepare.ROOT / "build/anr_tools/anr_replay"
MIN_PSNR = 82.0
MAX_ERROR = 8
DEFAULT_PHASES = (0.5, 0.33333334, 0.66666667)


def rgb10_metrics(reference, candidate, pixel_count):
    """Percentages are of individual RGB codes (not pixels); ignore alpha."""
    if pixel_count < 1 or any(path.stat().st_size != pixel_count * 4 for path in (reference, candidate)):
        raise ValueError("unexpected RGB10A2 output length")
    histogram = [0] * 1024
    with reference.open("rb") as original, candidate.open("rb") as optimized:
        while chunk := original.read(1 << 18):
            expected = struct.iter_unpack("<I", chunk)
            actual = struct.iter_unpack("<I", optimized.read(len(chunk)))
            for (left,), (right,) in zip(expected, actual):
                for shift in (0, 10, 20):
                    delta = abs(((left >> shift) & 1023) - ((right >> shift) & 1023))
                    histogram[delta] += 1
    components = 3 * pixel_count
    squared = sum(count * delta * delta for delta, count in enumerate(histogram))
    return {
        "psnr_rgb10_db": 10 * math.log10(1023**2 * components / squared) if squared else "infinity",
        "max_abs_q10": max(delta for delta, count in enumerate(histogram) if count),
        "pct_gt_1q": 100 * sum(histogram[2:]) / components,
        "pct_gt_4q": 100 * sum(histogram[5:]) / components,
    }


def passes_gate(metrics):
    score = metrics["psnr_rgb10_db"]
    return (score == "infinity" or score >= MIN_PSNR) and metrics["max_abs_q10"] <= MAX_ERROR


def frame_constants(width, height, jitter, history):
    # Match fsr4_anr_frame_constants: pixel-space motion, reversed Z, no matrices.
    flags = 128 | 1
    if history:
        flags |= 256
    identity_basis = (1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)
    return struct.pack("<8f11I32f", 0.1, 1000, 0.1, 1000, 1, 1, *jitter, flags,
                       width, height, width, height, *([0] * 6), *identity_basis, *identity_basis, *([0] * 8))


def generate_inputs(directory, width, height, scene="tilted"):
    if scene not in ("flat", "tilted"):
        raise ValueError("unknown depth scene")
    directory.mkdir()
    # Nonintegral velocities and edge offsets avoid exact half-texel ties on whole rows.
    background = (2.312, -0.873)
    foreground = (-7.273, 3.183)
    for frame, jitter in enumerate(((0.137, -0.291), (-0.219, 0.347))):
        header = "frame.bin" if frame else "frame0.bin"
        (directory / header).write_bytes(frame_constants(width, height, jitter, bool(frame)))
        motion_name = "motion10.bin" if frame else "motion0.bin"
        motion_codes = [struct.pack("<ee", -dx, -dy) for dx, dy in (background, foreground)]
        with (directory / f"color{frame}.bin").open("wb") as colors, \
             (directory / f"depth{frame}.bin").open("wb") as depths, \
             (directory / motion_name).open("wb") as motions:
            color_row = bytearray(4 * width)
            depth_row = bytearray(4 * width)
            motion_row = bytearray(4 * width)
            for y in range(height):
                by = y + jitter[1] - frame * background[1]
                fy = y + jitter[1] - frame * foreground[1] - height * 0.47
                for x in range(width):
                    bx = x + jitter[0] - frame * background[0]
                    fx = x + jitter[0] - frame * foreground[0] - width * 0.53
                    near = abs(fx + 0.17 * fy) < 0.19 * width and abs(fy) < 0.21 * height
                    if near:
                        stripe = math.sin(fx * 0.071 + fy * 0.033)
                        red = 721 + 94 * stripe
                        green = 313 + 70 * stripe
                        blue = 227 - 53 * stripe
                        depth = 0.73
                        # sil_cells picks the strict depth extrema in a 3x3 window.
                        # On a flat moving plane, float atomic summation can flip an
                        # exact tie between two different flows, even in oracle vs oracle.
                        if scene == "tilted":
                            depth += 0.04 * fx / width + 0.027 * fy / height
                    else:
                        distance = abs((by - bx * 0.237 + 0.319) % 27 - 13.5)
                        wire = max(0, 1 - distance / 1.17)
                        red = 203 + 431 * bx / width + 143 * wire
                        green = 265 + 367 * by / height - 145 * wire
                        blue = 447 + 113 * math.sin(bx * 0.029 - by * 0.017) + 85 * wire
                        depth = 0.063 + 0.021 * by / height
                        if scene == "tilted":
                            depth += 0.006 * bx / width
                    packed = int(red + 0.5) | (int(green + 0.5) << 10) | (int(blue + 0.5) << 20) | (3 << 30)
                    offset = 4 * x
                    struct.pack_into("<I", color_row, offset, packed)
                    struct.pack_into("<f", depth_row, offset, depth)
                    motion_row[offset:offset + 4] = motion_codes[1 if near else 0]
                colors.write(color_row)
                depths.write(depth_row)
                motions.write(motion_row)


def load_manifest(runtime):
    manifest.validate_one(runtime)
    data = json.loads((runtime / "manifest.json").read_text())
    if data.get("release") != prepare.V20_RELEASE or data["schema"] != "fsr4_anr_runtime_v2":
        raise ValueError("the parity gate requires a V.B20 runtime")
    return data


def get_oracle(addon, backend, cache):
    if not addon.is_file() or addon.suffix.lower() != ".zip":
        raise ValueError("--addon must be a V.B20 addon ZIP")
    # Include the translator/compiler and recipe, not just the checkpoint name.
    key = hashlib.sha256(addon.read_bytes())
    key.update(Path(prepare.__file__).read_bytes())
    for command in (["xcrun", "metal", "--version"], ["spirv-cross", "--revision"]):
        key.update(subprocess.check_output(command, stderr=subprocess.STDOUT, timeout=30))
    oracle = cache / f"v20-{backend}-{key.hexdigest()}"
    if not oracle.exists():
        prepare.prepare_v20(addon, oracle, backend, unoptimized=True)
    data = load_manifest(oracle)
    if data.get("oracle") is not True or data["backend"] != backend or data.get("metallib_mpp"):
        raise ValueError(f"invalid unoptimized reference in {oracle}")
    return oracle


def replay(runtime, inputs, output, phase, width, height, mpp):
    # Do not let inherited profiling, 3x, history dumps, or scheduler overrides
    # silently change the tested phase or make the timings incomparable.
    env = {key: value for key, value in os.environ.items() if not key.startswith(("ANR_", "FSR4_ANR_"))}
    env["FSR4_ANR_MPP"] = "1" if mpp else "0"
    command = [REPLAY, runtime, inputs, output, "8", str(phase), "-", "1", str(width), str(height)]
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=240)
    if result.returncode:
        raise ValueError(f"{output.name}: {result.stderr.strip()}")
    report = json.loads((output / "run.json").read_text())
    if (report["width"], report["height"], report["phase"]) != (width, height, phase) or report["mode_3x"]:
        raise ValueError(f"{output.name}: replay ran the wrong geometry or phase")
    if not math.isfinite(report["gpu_median_ms"]) or report["gpu_median_ms"] <= 0:
        raise ValueError(f"{output.name}: invalid GPU timing")
    return report


def mpp_runtime(runtime, data, report, scratch):
    if not data.get("mpp_kernels") or not data.get("metallib_mpp"):
        return None, "runtime has no MPP kernels"
    if "supports_apple10" in report:
        if not report["supports_apple10"]:
            return None, "GPU lacks Apple10 support"
        return runtime, None
    # Older replay binaries do not report mpp_active. Query the same default
    # device and make portable fallback fail rather than count it as MPP parity.
    probe = "import Metal; print(MTLCreateSystemDefaultDevice()?.supportsFamily(.apple10) == true)"
    result = subprocess.check_output(["xcrun", "swift", "-e", probe], text=True, timeout=120).strip()
    if result == "false":
        return None, "GPU lacks Apple10 support"
    if result != "true":
        raise ValueError("could not determine Metal GPU family")
    guarded = scratch / "mpp-required"
    shutil.copytree(runtime, guarded)
    guarded_manifest = json.loads((guarded / "manifest.json").read_text())
    for key in data["mpp_kernels"]:
        guarded_manifest["kernels"][key]["entry"] = "unavailable_portable_fallback"
    (guarded / "manifest.json").write_text(json.dumps(guarded_manifest))
    return guarded, None


def verify(addon, runtime, cache=None, width=1280, height=720, phases=DEFAULT_PHASES, scene="tilted"):
    if not REPLAY.is_file():
        raise ValueError(f"build {REPLAY} before running the parity gate")
    data = load_manifest(runtime)
    if data.get("oracle"):
        raise ValueError("--runtime must be the optimized candidate, not the oracle")
    limits = data["sizes"]
    if not all(low <= value <= high for value, low, high in zip((width, height), limits["min"], limits["max"])):
        raise ValueError("geometry outside V.B20 limits")
    if not phases or not all(0 < phase < 1 for phase in phases):
        raise ValueError("phases must be a nonempty list of fractions between 0 and 1")
    summary = {
        "reference_version": "V.B20-unoptimized-SPIR-V",
        "backend": data["backend"],
        "encoding": "pq10",
        "scene": scene,
        "width": width,
        "height": height,
        "bars": {"min_psnr_rgb10_db": MIN_PSNR, "max_abs_q10": MAX_ERROR},
        "percentage_basis": "RGB components",
        "oracle_repeatability": [],
        "tests": [],
        "passed": True,
    }
    with tempfile.TemporaryDirectory(prefix="anr-parity-") as temporary:
        scratch = Path(temporary)
        oracle = get_oracle(addon, data["backend"], cache or scratch)
        inputs = scratch / "inputs"
        generate_inputs(inputs, width, height, scene)
        for index, phase in enumerate(phases):
            reference = scratch / f"oracle-{index}"
            baseline = replay(oracle, inputs, reference, phase, width, height, False)
            if baseline.get("mpp_active"):
                raise ValueError("oracle unexpectedly used MPP")
            # SPIR-V gather uses parallel float atomics. Check the reference's
            # own noise floor; an unstable reference cannot certify a candidate.
            repeated = scratch / f"repeat-{index}"
            replay(oracle, inputs, repeated, phase, width, height, False)
            noise = rgb10_metrics(reference / "out.bin", repeated / "out.bin", width * height)
            stable = passes_gate(noise)
            summary["oracle_repeatability"].append({"phase": phase, **noise, "passed": stable})
            if not stable:
                summary["passed"] = False
            if index == 0:
                mpp, summary["mpp_skip_reason"] = mpp_runtime(runtime, data, baseline, scratch)
                summary["device"] = baseline["device"]
            for mode, candidate in (("portable", runtime), ("mpp", mpp)):
                if candidate is None:
                    continue
                output = scratch / f"{mode}-{index}"
                report = replay(candidate, inputs, output, phase, width, height, mode == "mpp")
                if candidate == runtime and bool(report.get("mpp_active")) != (mode == "mpp"):
                    raise ValueError(f"{output.name}: requested backend was not active")
                metrics = rgb10_metrics(reference / "out.bin", output / "out.bin", width * height)
                passed = passes_gate(metrics)
                summary["tests"].append({
                    "phase": phase,
                    "mode": mode,
                    **metrics,
                    "gpu_median_ms": report["gpu_median_ms"],
                    "oracle_gpu_median_ms": baseline["gpu_median_ms"],
                    "speedup_vs_oracle": baseline["gpu_median_ms"] / report["gpu_median_ms"],
                    "passed": passed,
                })
                if not passed:
                    summary["passed"] = False
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--addon", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--oracle-cache", type=Path)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--scene", choices=("tilted", "flat"), default="tilted",
                        help="tilted: parity scene; flat: original exact depth-tie stress scene (same thresholds)")
    parser.add_argument("--phases", default=",".join(map(str, DEFAULT_PHASES)))
    args = parser.parse_args()
    try:
        phases = tuple(float(value) for value in args.phases.split(","))
        result = verify(args.addon, args.runtime, args.oracle_cache, args.width, args.height, phases, args.scene)
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        result = {"passed": False, "error": str(error)}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
