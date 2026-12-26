#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""GPU regression: a few NaN/Inf input pixels must not damage the whole frame.

Before the auto-exposure guard one invalid texel made the measured exposure
invalid, so every output pixel of that frame was wrong. The damage has to stay
near the invalid pixels, and it has to fade instead of living in the history.
"""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
RENDER_WIDTH, RENDER_HEIGHT = 160, 96
OUTPUT_WIDTH, OUTPUT_HEIGHT = 320, 192
FRAME_COUNT, INVALID_FRAME = 5, 1
INVALID_VALUES = (math.nan, math.inf, -math.inf, -5.0)
VISIBLE_ERROR = 0.05
# 4 invalid texels cover 16 output pixels; the filters spread them a little.
MAXIMUM_DAMAGED_PIXELS = OUTPUT_WIDTH * OUTPUT_HEIGHT // 50
MODELS = (
    ("4.1.1", "exact-fast", ()),
    ("4.1.1", "lossy", ()),
    ("4.1.1", "lossy", ("--reduced-grid",)),
    ("4.1.2", "int8-lite", ()),
)


def input_pixel(x, y):
    return (.45 + .35 * math.sin(x * .11) * math.cos(y * .07), .4 + .3 * math.sin((x + y) * .05),
            .3 + .25 * math.cos(x * .021 - y * .13), 1.0)


def write_recording(folder, invalid, auto_exposure):
    folder.mkdir()
    frames = [{"jitter": [index * .5 % 1 - .5, index / 3 % 1 - .5], "reset": index == 0}
              for index in range(FRAME_COUNT)]
    (folder / "meta.json").write_text(json.dumps({
        "preset": "performance", "render_width": RENDER_WIDTH, "render_height": RENDER_HEIGHT,
        "upscale_width": OUTPUT_WIDTH, "upscale_height": OUTPUT_HEIGHT, "frames": FRAME_COUNT,
        "low_res_mv": True, "depth_inverted": False, "auto_exposure": auto_exposure,
        "pre_exposure": 1.0, "colorspace": "linear", "frame": frames}))
    pixels = RENDER_WIDTH * RENDER_HEIGHT
    for index, frame in enumerate(frames):
        color = bytearray()
        for y in range(RENDER_HEIGHT):
            for x in range(RENDER_WIDTH):
                color += struct.pack("<4e", *input_pixel(x + frame["jitter"][0], y + frame["jitter"][1]))
        if invalid and index == INVALID_FRAME:
            for position, value in enumerate(INVALID_VALUES):
                offset = ((20 + position * 16) * RENDER_WIDTH + 80) * 8
                color[offset:offset + 6] = struct.pack("<3e", value, value, value)
        prefix = f"f{index:02d}_"
        (folder / (prefix + "color.bin")).write_bytes(color)
        (folder / (prefix + "depth.bin")).write_bytes(struct.pack("<f", .5) * pixels)
        (folder / (prefix + "mv.bin")).write_bytes(bytes(4 * pixels))


def upscale(recording, output, version, profile, flags):
    environment = {name: value for name, value in os.environ.items() if not name.startswith("FSR4_")}
    environment["FSR4_ROOT"] = str(ROOT)
    result = subprocess.run([str(ROOT / "tools/bin/fsr4mac"), "--fsr-version", version, "--profile", profile,
                             *flags, str(recording), str(output)],
                            cwd=ROOT, env=environment, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    size = OUTPUT_WIDTH * OUTPUT_HEIGHT * 4
    return [struct.unpack(f"<{size}e", (output / f"f{index:02d}_out.bin").read_bytes())
            for index in range(FRAME_COUNT)]


def damaged_pixels(clean, damaged):
    count = 0
    for offset in range(0, len(clean), 4):
        errors = [abs(damaged[offset + channel] - clean[offset + channel]) for channel in range(3)]
        # NaN fails every comparison, so test for "good" and count the rest.
        count += not all(error <= VISIBLE_ERROR for error in errors)
    return count


def main():
    with tempfile.TemporaryDirectory(prefix="fsr4-invalid-color-") as folder:
        base = Path(folder)
        for auto_exposure in (False, True):
            suffix = "auto" if auto_exposure else "manual"
            write_recording(base / f"clean-{suffix}", False, auto_exposure)
            write_recording(base / f"invalid-{suffix}", True, auto_exposure)
            for number, (version, profile, flags) in enumerate(MODELS):
                clean, damaged = (upscale(base / f"{kind}-{suffix}", base / f"out-{kind}-{suffix}-{number}",
                                          version, profile, flags) for kind in ("clean", "invalid"))
                counts = [damaged_pixels(*pair) for pair in zip(clean, damaged)]
                name = " ".join((version, profile, *flags, suffix, "exposure"))
                assert counts[0] == 0, (name, counts)
                assert 0 < counts[INVALID_FRAME] <= MAXIMUM_DAMAGED_PIXELS, (name, counts)
                assert counts[-1] <= counts[INVALID_FRAME], (name, counts)
                print(f"{name}: damaged pixels per frame {counts}")
    print("Invalid input colour: damage stays local for every model")


if __name__ == "__main__":
    main()
