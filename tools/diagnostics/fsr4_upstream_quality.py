#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare real Metal outputs to family-matched Exact outputs. Requires NumPy.

  python3 tools/diagnostics/fsr4_upstream_quality.py --self-test
  python3 tools/diagnostics/fsr4_upstream_quality.py --quick --out report.json
  python3 tools/diagnostics/fsr4_upstream_quality.py --full --scratch /Volumes/FastDisk

Synthetic adaptations of research/pruning/{wires,ghost,fade,foliage_dots,rain,metric}.py,
not a replay of the Windows DLL or its game screenshot. Images are processed frame by
frame; temporary recordings, shader cache and outputs are removed after use. Allow
several GB of scratch space and install the project's models and both Nov 22 weights.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from fsr411_quality_scenes import (
    FADE_PERIOD, RESOLUTIONS, UPSTREAM_SCENES, generate_upstream, light_field,
    object_mask, sample_axes, spark_mask, upstream_frame, wire_rows,
)

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "tools/bin/fsr4mac"
RG_SHADER = ROOT / "src/fsr41x/shaders/fsr41x_reduced_grid.metal"
PINS = {
    "build/fsr411_lossy2/weights_lossy2.npz": "33ef308990fd749af2d7c833dfbb5ad1879220d7cf4002d3abd982c3c9a17143",
    "build/fsr412_lossy/initializers-lite-lossy.bin": "899dc09a238930f67742165d0c8f741150cc3ec83780198588256aaec655d981",
}


@dataclass(frozen=True)
class Profile:
    name: str
    profile: str
    version: str
    reference: str
    history_taps: int = 0
    new_look: bool = False

    def flags(self):
        flags = ["--profile", self.profile, "--optimize", "1", "--simd"]
        if self.history_taps:
            flags.extend(["--reduced-grid", f"--rg-h{self.history_taps}", "--rg-d5",
                          "--rg-no-tile", "--frame-skip", "0", "--grid-div", "0", "--filter-width", "0"])
        else:
            flags.append("--no-reduced-grid")
        if self.new_look:
            flags.extend(["--neural-tile-size", "0", "--new-look"])
        return flags


def families():
    for version, exact, lossy in (("4.1.2", "int8-lite", "int8-lite-lossy"), ("4.1.1", "exact", "lossy2")):
        yield (Profile(exact, exact, version, exact),
               Profile(lossy, lossy, version, exact, new_look=version == "4.1.2"),
               Profile(f"{lossy}/RG-H9-FP32", lossy, version, exact, history_taps=9),
               Profile(f"{lossy}/RG-H5-FP32", lossy, version, exact, history_taps=5))


def display_rgb(linear):
    values = np.clip(linear, 0, 1)
    return np.where(values <= .0031308, values * 12.92, 1.055 * values ** (1 / 2.4) - .055)


def wire_samples(rgb, width, height, frame):
    # Match wires.py: brightest mean sRGB in three rows at each wire column.
    columns = np.arange(2, width - 2)
    samples = []
    for center in wire_rows(columns + .5, width, height, frame):
        rows = np.floor(center).astype(int)
        if np.any((rows < 1) | (rows >= height - 1)):
            raise ValueError("wire left the evaluation area")
        levels = [rgb[rows + offset, columns].mean(axis=1) for offset in (-1, 0, 1)]
        samples.append(np.maximum.reduce(levels))
    return np.concatenate(samples)


def dark_flecks(output, exact):
    # Compute the 3x3 median only at plausible defects; no full-size 9-plane stack.
    level = output.mean(axis=2)
    delta = exact.mean(axis=2) - level
    height, width = level.shape
    rows, columns = np.nonzero(delta > .15)
    valid = ((rows > .16 * height) & (rows < .88 * height) & (columns > 0) & (columns < width - 1))
    rows = rows[valid]
    columns = columns[valid]
    count = 0
    for start in range(0, rows.size, 65536):
        ys = rows[start:start + 65536]
        xs = columns[start:start + 65536]
        neighbors = [level[ys + dy, xs + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        count += np.count_nonzero(np.median(neighbors, axis=0) - level[ys, xs] > .15)
    return int(count)


def fade_lag(reference, output):
    # Phase of the fundamental over whole cycles: positive means output lags.
    # Unlike the time of the maximum, this resolves fractional frames and isn't
    # affected by a constant offset or a positive change of gain.
    if len(output) < FADE_PERIOD or len(output) % FADE_PERIOD:
        raise ValueError("fade metric needs whole measured cycles")
    basis = np.exp(-2j * np.pi * np.arange(len(output)) / FADE_PERIOD)
    exact_phase = np.dot(reference - np.mean(reference), basis)
    output_phase = np.dot(output - np.mean(output), basis)
    if abs(exact_phase) < 1e-8:
        raise ValueError("no measurable fade in Exact output")
    if abs(output_phase) < 1e-8:
        return None  # A constant result has no phase.
    return float(-np.angle(output_phase * exact_phase.conjugate()) * FADE_PERIOD / (2 * np.pi))


def psnr(squared_error, samples, peak=1):
    # RFC-compliant JSON: null means +infinity for a zero-error comparison.
    return 10 * math.log10(peak * peak * samples / squared_error) if squared_error else None


def measure(name, pairs, width, height):
    """Pairs are (frame number, Exact linear RGB, candidate linear RGB)."""
    x, y = sample_axes(width, height)
    lamps = light_field(x, y, width, height) > .4 if name == "fading_lights" else None
    squared_error = 0.0
    linear_squared_error = 0.0
    samples = 0
    off = 0
    region_samples = 0
    wake_errors = []
    exact_levels = []
    levels = []
    flicker = []
    previous_wire = None
    for frame, reference, candidate in pairs:
        exact = display_rgb(reference)
        output = exact if candidate is reference else display_rgb(candidate)
        error = output - exact
        squared_error += float(np.sum(np.square(error), dtype=np.float64))
        linear_squared_error += float(np.sum(np.square(candidate - reference), dtype=np.float64))
        samples += error.size
        if name == "panning_wires":
            wire = wire_samples(output, width, height, frame)
            levels.append(float(wire.mean()))
            exact_levels.append(float(wire_samples(exact, width, height, frame).mean()))
            if previous_wire is not None:
                flicker.append(float(np.abs(wire - previous_wire).mean() * 255))
            previous_wire = wire
        elif name == "ghosting_occluder":
            wake = object_mask(x, y, width, height, frame - 1) & ~object_mask(x, y, width, height, frame)
            wake_errors.append(np.abs(error[wake]).mean(axis=1) * 255)
        elif name == "fading_lights":
            # Retain physical linear brightness, including highlights above 1.
            exact_levels.append(float(reference[lamps].mean(dtype=np.float64)))
            levels.append(float(candidate[lamps].mean(dtype=np.float64)))
        elif name == "dark_flecks_detail":
            off += dark_flecks(output, exact)
        elif name == "sparks_no_mv":
            # Include actual cores, fringes and the particles' one-frame trail.
            region = spark_mask(x, y, width, height, frame, grow=3)
            region |= spark_mask(x, y, width, height, frame - 1, grow=3)
            off += int(np.count_nonzero(np.max(np.abs(error[region]), axis=1) > 16 / 255))
            region_samples += int(region.sum())
        else:
            raise ValueError(f"unknown metric scene: {name}")
    if not samples:
        raise ValueError("no measured images")
    result = {
        "rgb_samples": samples,
        "srgb_squared_error": squared_error,
        "linear_squared_error": linear_squared_error,
        "psnr_db": psnr(squared_error, samples),
    }
    if name == "panning_wires":
        result["wire_brightness_pct"] = 100 * sum(levels) / sum(exact_levels)
        result["wire_flicker"] = float(np.mean(flicker))
    elif name == "ghosting_occluder":
        errors = np.concatenate(wake_errors)
        if not errors.size:
            raise ValueError("empty disoccluded wake")
        result["ghost_error"] = {"mean": float(errors.mean(dtype=np.float64)), "p99": float(np.percentile(errors, 99))}
        result["wake_pixels"] = int(errors.size)
    elif name == "fading_lights":
        result["fade_lag_frames"] = fade_lag(exact_levels, levels)
    elif name == "dark_flecks_detail":
        result["dark_flecks_count"] = off
    elif name == "sparks_no_mv":
        result["spark_pixels_off"] = off
        result["spark_region_pixels"] = region_samples
    return result


def linear_image(folder, frame, width, height):
    path = folder / f"f{frame:02d}_out.bin"
    if path.stat().st_size != width * height * 8:
        raise ValueError(f"invalid RGBA16F output size: {path}")
    rgba = np.fromfile(path, dtype="<f2").reshape(height, width, 4)
    if not np.isfinite(rgba).all():
        raise ValueError(f"nonfinite output: {path}")
    return rgba[..., :3].astype(np.float32)


def image_pairs(reference, candidate, resolution, warmup, frames):
    _, _, width, height, _ = resolution
    for frame in range(warmup, frames):
        exact = linear_image(reference, frame, width, height)
        output = exact if reference == candidate else linear_image(candidate, frame, width, height)
        yield frame, exact, output


def verify_weights():
    for name, expected in PINS.items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"missing/wrong dll-2026-11-22 weights: {path}; install both Nov 22 weight sets")


def gpu_run(profile, recording, output, cache, frames, ae):
    flags = profile.flags()
    cmd = [RUNNER, "--fsr-version", profile.version, recording, output, "--root", ROOT, "--builddir", cache, *flags]
    # A user's live overrides (especially weights, temporal quality and tiles)
    # must not silently change the meaning of a quality report.
    env = {key: value for key, value in os.environ.items() if not key.startswith("FSR4_")}
    subprocess.run(cmd, env=env, cwd=ROOT, check=True)
    report = json.loads((output / "run.json").read_text())
    rg = bool(profile.history_taps)
    expected = {
        "fsr_version": profile.version,
        "profile": profile.profile,
        "colorspace": "linear",
        "backend": "int8-simd",
        "reduced_grid": rg,
        "rg_fallback_frames": 0,
        "benchmark_iterations": 0,
        "diagnostic_gpu_copies": False,
    }
    if profile.version == "4.1.2":
        expected["new_look"] = profile.new_look
    if rg:
        expected.update(rg_h5=profile.history_taps == 5, rg_d5=True, rg_skipped_frames=0)
    for key, value in expected.items():
        if report[key] != value:
            raise ValueError(f"{profile.name}: expected {key}={value}, got {report[key]}")
    measurements = report["measurements"]
    if len(measurements) != frames:
        raise ValueError(f"{profile.name}: incomplete GPU sequence")
    for index, row in enumerate(measurements):
        if (row["frame"] != index or row["rg_active"] != rg or row["exposure_mode"] != (2 if ae else 0)
                or row["backend"] != report["backend"] or bool(row["effective_reset"]) != (index == 0)):
            raise ValueError(f"{profile.name}: unexpected frame, backend, RG, reset or AE at frame {index}")
    return {
        "device": report["device"],
        "backend": report["backend"],
        "variant": report["variant"],
        "flags": flags,
        "rg_grid": report["rg_grid"],
        "reused_frames": report["reused_frames"],
    }


def summary(cases):
    samples = sum(case["rgb_samples"] for case in cases.values())
    error = sum(case["srgb_squared_error"] for case in cases.values())
    linear_error = sum(case["linear_squared_error"] for case in cases.values())
    return {
        "wire_brightness_pct": cases["panning_wires"]["wire_brightness_pct"],
        "wire_flicker": cases["panning_wires"]["wire_flicker"],
        "ghost_error": cases["ghosting_occluder"]["ghost_error"],
        "fade_lag_frames": cases["fading_lights"]["fade_lag_frames"],
        "dark_flecks_count": {f"AE={ae}": cases[f"dark_flecks_detail/AE={ae}"]["dark_flecks_count"] for ae in (0, 1)},
        "spark_pixels_off": cases["sparks_no_mv"]["spark_pixels_off"],
        "overall_psnr_db": psnr(error, samples),
        "linear_psnr_db_peak_3": psnr(linear_error, samples, peak=3),
    }


def evaluate_preset(preset, frames, warmup, hdr, workspace):
    resolution = RESOLUTIONS[preset]
    width, height = resolution[2:4]
    results = {}
    for name in UPSTREAM_SCENES:
        exposures = (False, True) if name == "dark_flecks_detail" else (False,)
        for ae in exposures:
            case = f"{name}/AE={int(ae)}" if len(exposures) > 1 else name
            with tempfile.TemporaryDirectory(dir=workspace) as scene_dir:
                folder = Path(scene_dir)
                recording = folder / "input"
                generate_upstream(recording, name, preset, frames, auto_exposure=ae, hdr=hdr)
                for family in families():
                    with tempfile.TemporaryDirectory(dir=folder) as exact_dir:
                        reference = Path(exact_dir)
                        for profile in family:
                            print(f"[{preset}] {case}: {profile.name} vs {profile.reference}", flush=True)
                            with tempfile.TemporaryDirectory(dir=folder) as candidate_dir:
                                output = reference if profile.name == profile.reference else Path(candidate_dir)
                                run = gpu_run(profile, recording, output, workspace / "cache", frames, ae)
                                pairs = image_pairs(reference, output, resolution, warmup, frames)
                                metrics = measure(name, pairs, width, height)
                                metrics["run"] = run
                                row = results.setdefault(profile.name, {"reference": profile.reference, "scenes": {}})
                                row["scenes"][case] = metrics
    for row in results.values():
        row["metrics"] = summary(row["scenes"])
    return {"resolution": list(resolution[:4]), "profiles": results}


def print_table(preset, profiles):
    print(f"\n{preset:6s} {'profile':27s}  wire %  flicker    ghost mean/p99  lag(fr)  flecks AE0/AE1  spark off  PSNR dB")
    for profile, data in profiles.items():
        row = data["metrics"]
        ghost = row["ghost_error"]
        dots = row["dark_flecks_count"]
        lag = row["fade_lag_frames"]
        lag_label = 'n/a' if lag is None else f'{lag:.3f}'
        db = row["overall_psnr_db"]
        db_label = '+inf' if db is None else f'{db:.2f}'
        print(f"       {profile:27s} {row['wire_brightness_pct']:7.2f} {row['wire_flicker']:8.3f} "
              f"{ghost['mean']:8.3f}/{ghost['p99']:<7.3f} {lag_label:>7}  {dots['AE=0']:6d}/{dots['AE=1']:<6d} "
              f"{row['spark_pixels_off']:9d} {db_label:>8}")


def self_test():
    """Use in-memory fixtures only. Check signed/subpixel metrics, not just finiteness."""
    def check(condition, reason):
        if not condition:
            raise ValueError("self-test failed: " + reason)

    resolution = RESOLUTIONS["fast"]
    rw, rh, width, height, _ = resolution
    x, y = sample_axes(width, height)
    identity = {}
    altered = {}
    for name in UPSTREAM_SCENES:
        color, motion, depth, jitter = upstream_frame(name, 3, resolution)
        check(color.shape == (rh, rw, 4) and color.dtype == "<f2", "RGBA16F layout")
        check(motion.shape == (rh, rw, 2) and motion.dtype == "<f2", "RG16F layout")
        check(depth.shape == (rh, rw) and depth.dtype == "<f4", "R32F layout")
        check(all(np.isfinite(array).all() for array in (color, motion, depth)), name + " finite inputs")
        check(np.all(color[..., 3] == 1) and color[..., :3].max() > 1, name + " linear HDR")
        sdr = upstream_frame(name, 3, resolution, hdr=False)[0]
        check(sdr.max() <= 1 and sdr.min() >= 0, name + " linear SDR")
        check(max(map(abs, jitter)) < .5 and jitter != upstream_frame(name, 4, resolution)[3], "jitter phase")
        if name == "ghosting_occluder":
            obj = depth < .5
            check(obj.any() and np.all(motion[obj] < 0) and not motion[~obj].any(), "depth and reverse object MV")
        elif name in ("sparks_no_mv", "fading_lights"):
            check(not motion.any(), name + " zero MV")
        elif name == "panning_wires":
            check(np.all(motion[..., 1] > 0) and not motion[..., 0].any(), "reverse wire MV")
        else:
            check(np.all(motion[..., 0] > 0) and not motion[..., 1].any(), "reverse detail MV")

        def synthetic_pairs(inject):
            for frame in range(1, FADE_PERIOD + 1):
                ref = np.full((height, width, 3), .35, dtype=np.float32)
                if name == "fading_lights":
                    ref[:] = .35 + .25 * np.sin(2 * np.pi * frame / FADE_PERIOD)
                out = ref.copy() if inject else ref
                if inject and name == "panning_wires":
                    for center in wire_rows(x, width, height, frame):
                        out[np.abs(y - center) < 2] = .08 + .06 * (frame % 2)
                    out[0] = 1  # Brightening off the wire does not restore the line.
                elif inject and name == "ghosting_occluder":
                    wake = object_mask(x, y, width, height, frame - 1) & ~object_mask(x, y, width, height, frame)
                    out[wake] = .8
                    out[0] = 0  # Not in the wake; it must not enter either ghost statistic.
                elif inject and name == "fading_lights":
                    out[:] = .35 + .25 * np.sin(2 * np.pi * (frame - 1) / FADE_PERIOD)
                elif inject and name == "dark_flecks_detail":
                    out[height // 2, width // 2] = 0
                    out[height // 2 + 10:height // 2 + 17, 80:87] = 0  # Broad drop; only four corners are isolated.
                elif inject and name == "sparks_no_mv":
                    core = spark_mask(x, y, width, height, frame)
                    row, col = np.argwhere(core)[0]
                    out[row, col, 0] = 0
                    out[0, 0] = 0  # Outside the three-pixel halo.
                yield frame, ref, out

        identity[name] = measure(name, synthetic_pairs(False), width, height)
        altered[name] = measure(name, synthetic_pairs(True), width, height)
        check(identity[name]["psnr_db"] is None and altered[name]["psnr_db"] is not None, name + " PSNR")
    check(identity["panning_wires"]["wire_brightness_pct"] == 100, "Exact wire baseline")
    check(identity["panning_wires"]["wire_flicker"] == 0, "stable wire")
    check(altered["panning_wires"]["wire_brightness_pct"] < 100 and altered["panning_wires"]["wire_flicker"] > 0,
          "wire dimming/flicker")
    expected_ghost = np.diff(display_rgb(np.array([.35, .8], np.float32)))[0] * 255
    for stat in ("mean", "p99"):
        check(np.isclose(altered["ghosting_occluder"]["ghost_error"][stat], expected_ghost), "wake pixel selection")
    check(abs(identity["fading_lights"]["fade_lag_frames"]) < 1e-6, "zero lag")
    check(abs(altered["fading_lights"]["fade_lag_frames"] - 1) < 1e-6, "one-frame lag")
    check(altered["dark_flecks_detail"]["dark_flecks_count"] == 5 * FADE_PERIOD, "isolated dark flecks")
    check(altered["sparks_no_mv"]["spark_pixels_off"] == FADE_PERIOD, "spark pixels off")
    check(abs(psnr(.01, 1) - 20) < 1e-8, "PSNR units")
    print("Self-test passed: 5 linear HDR/SDR scenes, jitter, motion/depth, Exact baselines and injected defects. No GPU used.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", "--dry-run", action="store_true", help="in-memory NumPy oracle checks; no files/GPU")
    mode.add_argument("--quick", action="store_true", help="1080p Quality, 8 warmup + 12 measured frames (default)")
    mode.add_argument("--full", action="store_true", help="1080p Quality AND 1440p Balanced, 16 warmup + 24 measured frames")
    parser.add_argument("--preset", choices=RESOLUTIONS, help="override resolution selection; fast is a GPU smoke test")
    parser.add_argument("--range", choices=("sdr", "hdr"), default="hdr", help="linear RGB dynamic range (default: hdr)")
    parser.add_argument("--scratch", type=Path, help="existing directory for temporary recordings and shader cache")
    parser.add_argument("--out", type=Path, default=Path("fsr4-quality-report.json"), help="machine-readable JSON")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if sys.platform != "darwin" or not os.access(RUNNER, os.X_OK):
        parser.error(f"GPU runs require Apple Silicon macOS and a built {RUNNER}")
    if args.scratch and not args.scratch.is_dir():
        parser.error("--scratch must be an existing directory")
    verify_weights()
    # The runner compiles this source at runtime. Do not label v4.4's half3
    # accumulation FP32 simply because that older CLI also accepts --rg-h9.
    shader = RG_SHADER.read_text()
    if any(marker in shader for marker in ("half3 correction", "half3 filtSum", "half3 curSum")):
        parser.error("older half-accumulation reduced-grid shader; sync the FP32 runtime before measuring")
    presets = ("1080p", "1440p") if args.full else ("1080p",)
    if args.preset:
        presets = (args.preset,)
    frames, warmup = (40, 16) if args.full else (20, 8)
    report = {
        "schema_version": 1,
        "reference": "family-matched Metal Exact output, not analytic truth or the upstream DLL",
        "runner_sha256": hashlib.sha256(RUNNER.read_bytes()).hexdigest(),
        "rg_shader_sha256": hashlib.sha256(shader.encode()).hexdigest(),
        "rg_ablation": "H9 vs H5 Catmull-Rom history; both FP32, D5, auto grid divisor and filter width, no skip or color tile",
        "weights": {"full_grid_lossy_release": "dll-2026-11-22", "sha256": PINS,
                    "reduced_grid": "stock Lite / Exact Fast networks with reduced-grid reconstruction"},
        "range": f"linear-{args.range}",
        "frames": frames,
        "warmup_frames": warmup,
        "measured_frames": frames - warmup,
        "metric_definitions": {
            "overall_psnr_db": "pooled RGB MSE across all 6 cases, clipped sRGB display space, peak 1; null = +inf",
            "linear_psnr_db_peak_3": "unclipped linear RGB companion for HDR, peak 3; null = +inf",
            "wire_brightness_pct": "mean of brightest of 3 rows along each centerline, relative to family Exact",
            "wire_flicker": "mean absolute tracked wire change per consecutive measured frame, in sRGB levels of 255",
            "ghost_error": "mean and p99 of per-pixel mean absolute RGB error in the newly disoccluded wake, sRGB levels of 255",
            "fade_lag_frames": "signed shift of linear lamp ROI fundamental vs Exact, modulo 12; positive = late, null = no signal",
            "dark_flecks_count": "pixel-frames in detail band, mean sRGB >0.15 below both Exact and candidate 3x3 median",
            "spark_pixels_off": "pixel-frames with any sRGB channel >16/255 off Exact, within current/previous sparks + 3px halo",
        },
        "presets": {},
    }
    with tempfile.TemporaryDirectory(prefix="fsr4-oracle-", dir=args.scratch) as temporary:
        for preset in presets:
            result = evaluate_preset(preset, frames, warmup, args.range == "hdr", Path(temporary))
            report["presets"][preset] = result
            print_table(preset, result["profiles"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Report: {args.out}")


if __name__ == "__main__":
    main()
