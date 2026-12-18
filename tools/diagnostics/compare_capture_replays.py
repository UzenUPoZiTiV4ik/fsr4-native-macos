#!/usr/bin/env python3
"""Compare a saved FSR4Mac build with the current CLI and a manager's shaders."""

import argparse
import filecmp
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from analyze_motion_capture import read_capture


ROOT = Path(__file__).resolve().parents[2]
# The two RG profiles select the regular networks at a reduced resolution.
MODES = {
    "Full": ("4.1.1", "exact-fast", None),
    "Lite": ("4.1.2", "int8-lite", None),
    "Full RG": ("4.1.1", "lossy2", 0),
    "Lite RG": ("4.1.2", "int8-lite-lossy", 0),
    "Fast Beta": ("4.1.2", "int8-lite-lossy", 4),
}


def prepare_inputs(capture, directory):
    _, _, frames, warnings = read_capture(capture)
    if warnings:
        raise ValueError(f"{capture}: {' '.join(warnings)}")

    first = frames[0].meta
    fixed = ("rw", "rh", "uw", "uh", "rcas", "sharpness")
    metadata = []
    for index, frame in enumerate(frames):
        info = frame.meta
        if any(info[key] != first[key] for key in fixed):
            raise ValueError(f"{capture}: size or sharpening changed at frame {index}")
        prefix = f"f{index:02}_"
        frame.color.astype("<f2").tofile(directory / (prefix + "color.bin"))
        frame.motion.astype("<f2").tofile(directory / (prefix + "mv.bin"))
        frame.depth.tofile(directory / (prefix + "depth.bin"))
        np.array([1.0], dtype="<f4").tofile(directory / (prefix + "exposure.bin"))
        metadata.append(dict(
            jitter=info["jitter"], mv_scale=info["mvScale"], reset=index == 0 or bool(info["reset"]),
            pre_exposure=info["preExposure"], auto_exposure=bool(info["autoExposure"]),
            depth_inverted=bool(info["depthReversed"]), low_res_mv=not info["outputResMV"],
            jittered_mv=bool(info["jitteredMV"]),
        ))

    testcase = dict(
        preset="quality", colorspace="linear", frames=len(frames), frame=metadata,
        render_width=first["rw"], render_height=first["rh"],
        upscale_width=first["uw"], upscale_height=first["uh"],
        rcas=first["rcas"], sharpness=first["sharpness"],
    )
    return testcase


def replay(cli_root, runtime, inputs, output, mode):
    version, profile, skip = MODES[mode]
    command = [cli_root / "tools/bin/fsr4mac", inputs, output, "--root", runtime,
               "--builddir", runtime / "build", "--no-compile", "--fsr-version", version,
               "--profile", profile]
    if skip is not None:
        command.extend(["--reduced-grid", "--rg-fast-history", "--frame-skip", str(skip)])
    env = {key: value for key, value in os.environ.items() if not key.startswith("FSR4_")}
    result = subprocess.run(command, env=env, cwd=cli_root, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{mode} at {runtime}: {result.stderr}")
    measurements = json.loads((output / "run.json").read_text())["measurements"]
    for frame in measurements:
        if bool(frame["rg_active"]) != (skip is not None) or (skip is not None and not frame["rg_fast_history"]):
            raise ValueError(f"{mode} at {runtime}: unexpected grid or history format")
    return measurements


def compare(inputs, baseline, runtime, mode, testcase):
    count = testcase["frames"]
    output_bytes = testcase["upscale_width"] * testcase["upscale_height"] * 8
    # Repeat the original Fast Beta test at the panel's 0.303 sharpening.
    if mode == "Fast Beta":
        testcase = dict(testcase, rcas=True, sharpness=0.303)
    (inputs / "meta.json").write_text(json.dumps(testcase))

    # Keep only one mode on disk at a time. Replays can be hundreds of MiB.
    with tempfile.TemporaryDirectory(dir=inputs) as temp:
        before, after = Path(temp) / "before", Path(temp) / "after"
        original = replay(baseline, baseline, inputs, before, mode)
        current = replay(ROOT, runtime, inputs, after, mode)
        if len(original) != count or len(current) != count:
            raise ValueError(f"{mode}: incomplete replay")
        for index, (left, right) in enumerate(zip(original, current)):
            for key in ("backend", "effective_reset", "rg_grid", "skipped_inference"):
                if left[key] != right[key]:
                    raise ValueError(f"{mode} frame {index}: {key} changed from {left[key]} to {right[key]}")
            name = f"f{index:02}_out.bin"
            if (before / name).stat().st_size != output_bytes:
                raise ValueError(f"{mode}: unexpected size for {name}")
            if not filecmp.cmp(before / name, after / name, shallow=False):
                raise ValueError(f"{mode}: {name} differs")
        return sum(frame["skipped_inference"] for frame in current)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="saved source tree with its CLI, models and shader cache")
    parser.add_argument("app", type=Path, help="FSR4Mac.app built from the current source tree")
    parser.add_argument("captures", nargs="+", type=Path, help="linear Quality capture directories")
    args = parser.parse_args()
    runtime = args.app.resolve() / "Contents/Resources/NativeRuntime"
    if not (runtime / "build/runtime-msl-v1").is_file():
        parser.error(f"missing packaged runtime in {args.app}")
    total = 0
    reused = dict.fromkeys(MODES, 0)
    for capture in args.captures:
        print(f"Checking {capture}", flush=True)
        with tempfile.TemporaryDirectory() as temp:
            inputs = Path(temp)
            testcase = prepare_inputs(capture, inputs)
            for mode in MODES:
                reused[mode] += compare(inputs, args.baseline.resolve(), runtime, mode, testcase)
            total += testcase["frames"]
    for mode in MODES:
        print(f"{mode}: {total} byte-identical frames, {reused[mode]} reused")


if __name__ == "__main__":
    main()
