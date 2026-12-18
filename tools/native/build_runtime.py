#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build a relocatable universal MetalFX hook with generated Metal source and model data."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ("exact-fast", "int8-lite", "int8-lite-lossy", "exact", "lossy", "lossy2", "int8-lite-pixfix")


def generate(script, *args):
    subprocess.run([sys.executable, ROOT / "tools" / script, *map(str, args)],
                   cwd=ROOT, stdout=subprocess.DEVNULL, check=True)


def build_hook(out, scratch):
    flags = ["-arch", "arm64", "-arch", "x86_64", "-mmacosx-version-min=26.0", "-O2", "-fobjc-arc",
             "-Isrc", "-Isrc/common", "-Isrc/live", "-Isrc/fsr402", "-Isrc/fsr41x",
             "-Isrc/anr", "-Isrc/netal"]
    shutil.copyfile(ROOT / "src/anr/anr_helpers.metal", out / "build/anr_helpers.metal")
    obj = scratch / "hook.o"
    subprocess.run(["clang", *flags, "-DFSR4_NATIVE_OVERRIDE=1", "-c", "hook/fsr4_metalfx.m", "-o", obj], cwd=ROOT, check=True)
    subprocess.run(["clang++", *flags, "-std=c++17", "-DFSR4_NATIVE_OVERRIDE=1", "-dynamiclib", obj,
                    "hook/fsr4_display_hook.mm", "hook/anr_metalfx.mm", "src/anr/anr_live.mm", "src/anr/anr_runtime.mm",
                    "-framework", "QuartzCore", "-framework", "CoreGraphics",
                    "src/live/fsr4_live.mm", "src/live/fsr4_panel.mm", "src/live/mfxswitch.mm",
                    "src/fsr41x/fsr411_live.mm", "src/fsr41x/fsr412_live.mm", "src/netal/netal_live.mm",
                    "-framework", "Foundation", "-framework", "Metal", "-framework", "MetalFX",
                    "-install_name", "@rpath/libfsr4hook.dylib", "-o", out / "libfsr4hook.dylib"],
                   cwd=ROOT, check=True)

    # The linker only ad-hoc signs the arm64 slice by default.
    library = out / "libfsr4hook.dylib"
    subprocess.run(["codesign", "--force", "--sign", "-", "--timestamp=none", library], check=True)
    subprocess.run(["codesign", "--verify", "--all-architectures", "--strict", library], check=True)


def export_graph(path, dest):
    manifest = json.loads(path.read_text())
    kernels = manifest["kernels"]
    if not set(manifest["order"] + ["ae", "ae_finalize", "rcas"]) <= kernels.keys():
        raise ValueError(f"Incomplete graph {path}")
    if path.parent.name != manifest["key"]:
        raise ValueError(f"Wrong shader key in {path}")
    out = dest / manifest["key"]
    out.mkdir()
    for entry in kernels.values():
        name = entry["library"]
        if Path(name).name != name or not name.endswith(".metal"):
            raise ValueError(f"Expected generated Metal source: {name}")
        for field in ("library", "literal_tables"):
            if not entry.get(field):
                continue
            file = path.parent / entry[field]
            if file.parent != path.parent or not file.stat().st_size:
                raise ValueError(f"Invalid shader asset {file}")
            expected = entry.get(field + "_sha256")
            if expected and hashlib.sha256(file.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Stale shader asset {file}")
            shutil.copyfile(file, out / file.name)
    if manifest["version"] == "4.1.2":
        init = Path(manifest["initializer"]).read_bytes()
        if hashlib.sha256(init).hexdigest() != manifest["initializer_sha256"]:
            raise ValueError("Lite initializer mismatch")
        (out / "initializer.bin").write_bytes(init)
        manifest["initializer"] = "initializer.bin"
    (out / "bindings.json").write_text(json.dumps(manifest, separators=(",", ":")) + "\n")


def build(out, scratch, args):
    build_dir = out / "build"
    build_dir.mkdir()
    src = Path("src/fsr41x")
    (out / src).mkdir(parents=True)
    shutil.copytree(ROOT / src / "shaders", out / src / "shaders")
    shutil.copyfile(ROOT / src / "fsr411_model.h", out / src / "fsr411_model.h")
    graphs = scratch / "graphs"
    for profile in dict.fromkeys(args.profiles):
        lite = profile.startswith("int8-lite")
        family = "fsr412" if lite else "fsr411"
        native = "int8-lite" if profile == "int8-lite-pixfix" else "exact" if profile == "exact-fast" else profile
        if native == "int8-lite-lossy":
            generate("fsr412/model_data.py", "--verify", "--root", ROOT)
            (build_dir / "fsr412_lossy").mkdir()
            receipt = Path("build/fsr412_lossy/import.json")
            shutil.copyfile(ROOT / receipt, out / receipt)
        for preset in dict.fromkeys(args.presets):
            ultra = preset == "ultraperformance"
            if not lite:
                init = Path("third_party/fsr411") / ("initializers-ultraperformance.bin" if ultra else "initializers.bin")
                (out / init).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / init, out / init)
            if profile in ("exact-fast", "int8-lite"):
                model = "lite" if lite else "full"
                generate("fsr412/rg_heads_weights.py", "--model", model, "--preset", preset,
                         "--output", build_dir / f"rg_heads_{model}_{preset}.bin")
            for tier in dict.fromkeys(args.tiers):
                suffix = "_ultraperformance" if ultra else ""
                if native.endswith("lossy"):
                    suffix += "_lossy"
                elif native == "lossy2":
                    suffix += "_lossy2"
                directory = build_dir / f"{family}_native_{tier}{suffix}"
                if not directory.exists():
                    generate("fsr412/native_model.py" if lite else "fsr411/gen_fsr411_native.py",
                             "--tier", tier, "--preset", preset, "--profile", native, "--outdir", directory)
                    for lock in directory.glob(".*.lock"):
                        lock.unlink()
                flags = (["--lossy", int(native.endswith("lossy")), "--pixelization-fix", int(profile.endswith("pixfix"))]
                         if lite else ["--profile", profile, "--post-cnb-alias", 1])
                for variant in dict.fromkeys(args.variants):
                    depth, low, jitter, color, exposure = variant
                    generate(f"{family}/compile_{family}.py", "--source-only", "--builddir", graphs,
                             "--res", tier, "--external-post-cnb", 1, "--optimize", 1,
                             "--ultra-performance", int(ultra), "--depth-inverted", depth,
                             "--low-res-mv", low, "--jittered-mv", jitter, "--colorspace", color,
                             "--auto-exposure", exposure, *flags)
    for path in sorted(graphs.glob("fsr41[12]_*/bindings.json")):
        # Lite-only builds generate a partial Full graph for shared exposure and RCAS.
        if "_pc1" in path.parent.name:
            export_graph(path, build_dir)
    (build_dir / "runtime-msl-v1").touch()
    build_hook(out, scratch)


def variant(value):
    fields = tuple(map(int, value.split(",")))
    if len(fields) != 5 or any(v not in range(4 if i == 3 else 2) for i, v in enumerate(fields)):
        raise argparse.ArgumentTypeError("expected depth,lowResMV,jitteredMV,colorSpace,autoExposure")
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory, never replaces a previous build")
    parser.add_argument("--tiers", nargs="+", type=int, choices=(1080, 2160, 4320), default=[1080, 2160])
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=PROFILES[:2])
    parser.add_argument("--presets", nargs="+", choices=("normal", "ultraperformance"), default=["normal"])
    parser.add_argument("--variants", type=variant, nargs="+", default=[(1, 1, 0, 0, 0)])
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        scratch = Path(tmp)
        out = scratch / "runtime"
        out.mkdir()
        build(out, scratch, args)
        out.rename(output)
    print(f"{len(list(output.glob('build/*/bindings.json')))} shader configurations in {output}")


if __name__ == "__main__":
    main()
