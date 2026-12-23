#!/usr/bin/env python3
"""Package the direct live encoder for arm64 iOS hosts alongside NativeRuntime."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CXX = ["xcrun", "--sdk", "iphoneos", "clang++", "-target", "arm64-apple-ios26.0",
       "-std=c++17", "-fobjc-arc", "-O2"]
TIERS = (1080, 2160)  # Every built-in iPhone and iPad display fits 2160.


def package_resources(runtime, dest):
    """Export only assets read by the Full, Lite and reduced-grid encoders."""
    graphs, models, shaders = (dest / name for name in ("Graphs", "Models", "Shaders"))
    for folder in (graphs, models, shaders):
        folder.mkdir(parents=True)
    source = runtime / "src/fsr41x"
    shutil.copyfile(source / "fsr411_model.h", shaders / "fsr411_model.h")
    for kernel in ("fsr411_helpers", "fsr411_reference", "fsr411_simd", "fsr411_mpp", "fsr41x_reduced_grid",
                   "fsr41x_rg_heads_mpp"):
        name = kernel + ".metal"
        shutil.copyfile(source / "shaders" / name, shaders / name)

    generated = runtime / "build"
    for suffix, preset in (("", "normal"), ("-ultraperformance", "ultraperformance")):
        name = f"initializers{suffix}.bin"
        shutil.copyfile(runtime / "third_party/fsr411" / name, models / name)
        for model in ("full", "lite"):
            name = f"rg_heads_{model}_{preset}.bin"
            shutil.copyfile(generated / name, models / name)

    for family in ("fsr411", "fsr412"):
        bindings = sorted(generated.glob(f"{family}_[0-9]*/bindings.json"))
        if not bindings:
            raise ValueError(f"Missing {family} shader graphs")
        for path in bindings:
            if path.parent.name.endswith("_px2"):  # CrossOver panel only
                continue
            if int(path.parent.name.split("_")[1]) not in TIERS:
                continue
            graph = json.loads(path.read_text())
            target = graphs / path.parent.name
            target.mkdir()
            files = {"bindings.json"}
            if family == "fsr412":
                files.add("initializer.bin")
            for kernel in graph["kernels"].values():
                files.add(kernel["library"])
                if kernel.get("literal_tables"):
                    files.add(kernel["literal_tables"])
            for name in files:
                if Path(name).name != name or Path(name).suffix not in (".metal", ".json", ".bin"):
                    raise ValueError(f"Unexpected iOS shader asset {name}")
                shutil.copyfile(path.parent / name, target / name)
        for tier in TIERS:
            for suffix in ("", "_ultraperformance"):
                folder = f"{family}_native_{tier}{suffix}"
                (models / folder).mkdir()
                for name in ("fsr411_native_manifest.json", "fsr411_native_params.bin", "fsr411_native_weights.bin"):
                    shutil.copyfile(generated / folder / name, models / folder / name)
    shutil.copyfile(generated / "runtime-msl-v1", graphs / "runtime-msl-v1")


def build(out, runtime=None):
    out.mkdir()
    if runtime:
        package_resources(runtime, out / "Resources")
    for header in ("live/fsr4_ios.h", "live/fsr4_live.h", "common/fsr4_input.h"):
        dest = out / "include" / header
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "src" / header, dest)
    shutil.copyfile(ROOT / "src/live/ios/mfxswitch.h", out / "include/mfxswitch.h")
    (out / "lib").mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        objects = []
        for source in ("live/ios/mfxswitch.mm", "live/fsr4_ios.mm", "live/fsr4_live.mm", "fsr41x/fsr411_live.mm", "fsr41x/fsr412_live.mm"):
            obj = scratch / Path(source).with_suffix(".o").name
            subprocess.run([*CXX, "-Isrc", "-Isrc/common", "-Isrc/live/ios", "-Isrc/live", "-Isrc/fsr402",
                            "-Isrc/fsr41x", "-c", "src/" + source, "-o", obj], cwd=ROOT, check=True)
            objects.append(obj)
        archive = out / "lib/libMFXSwitch.a"
        subprocess.run(["xcrun", "libtool", "-static", "-o", archive, *objects], check=True)
        # Link as a client would. Both weakly referenced encoders must survive dead stripping.
        probe = scratch / "probe"
        subprocess.run([*CXX, "-I", out / "include", "-x", "objective-c++", "-", "-x", "none",
                        archive, "-framework", "Foundation", "-framework", "Metal", "-lz",
                        "-Wl,-dead_strip", "-o", probe], check=True, text=True,
                       input='#include "mfxswitch.h"\nint main() { auto api=mfxswitch_get_api(MFXSWITCH_ABI_V1); return api->encode(nullptr); }')
        symbols = subprocess.check_output(["xcrun", "nm", "-U", probe], text=True)
        for model in ("fsr411", "fsr412"):
            if f"_{model}_encode_live_frame" not in symbols:
                raise RuntimeError(f"Missing {model} encoder in linked iOS executable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime", type=Path, help="Include iOS resources from a prepared installer runtime")
    args = parser.parse_args()
    build(args.output.resolve(), args.runtime)
