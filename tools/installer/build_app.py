#!/usr/bin/env python3
"""Build "FSR4 Installer.app" (and optionally a DMG) for a release.

The app bundles the same FSR 4.1 files as the CrossOver release zip
(tools/crossover/package_release.py) as Resources/payload.tar.gz. On install
it unpacks them to ~/Library/Application Support/fsr4-native-macos and runs
tools/crossover/crossover_fsr4.py there.

  python3 tools/installer/build_app.py v1.3 [--rev HEAD] [--out dist/release] [--dmg]
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools" / "crossover"))
import package_release  # noqa: E402

APP_NAME = "FSR4 Installer"
BUNDLE_ID = "org.fsr4mac.installer"
MIN_MACOS = "26.0"
SOURCES = sorted((HERE / "Sources").glob("*.swift"))


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd))
    subprocess.check_call([str(c) for c in cmd], **kw)


# Include the launcher's mode routing even when the bottle baseline is a
# release commit. Keep unrelated working-tree GPU experiments out of the tar.
MODE_SOURCES = ("hook/anr_metalfx.mm", "src/anr/anr_live.mm", "hook/fsr4_metalfx.m", "hook/fsr4_temporal.h", "hook/fsr4_activity.h", "src/live/fsr4_live.mm",
                "tools/crossover/crossover_fsr4.py")


def build_payload(rev: str, dest: Path) -> int:
    """Files of `rev` that the CrossOver install needs, as a tar.gz without a
    top-level folder. Returns the file count."""
    tar = subprocess.check_output(["git", "archive", "--format=tar", rev], cwd=ROOT)
    count = 0
    with tarfile.open(fileobj=io.BytesIO(tar)) as src, tarfile.open(dest, "w:gz", compresslevel=9) as dst:
        for member in src.getmembers():
            if not member.isfile() or member.name in MODE_SOURCES or not package_release.included(member.name):
                continue
            info = tarfile.TarInfo(member.name)
            info.size = member.size
            info.mode = member.mode
            info.mtime = 1767225600  # 2026-01-01: reproducible archive
            dst.addfile(info, src.extractfile(member))
            count += 1
        for name in MODE_SOURCES:
            data = (ROOT / name).read_bytes()
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), 0o755 if name.endswith(".py") else 0o644, 1767225600
            dst.addfile(info, io.BytesIO(data))
            count += 1
        guide = (ROOT / "tools" / "crossover" / "INSTALL.md").read_bytes()
        info = tarfile.TarInfo("INSTALL.md")
        info.size, info.mode, info.mtime = len(guide), 0o644, 1767225600
        dst.addfile(info, io.BytesIO(guide))
        for path,data,mode in package_release.model_payload():
            info=tarfile.TarInfo(path)
            info.size,info.mode,info.mtime=len(data),mode,1767225600
            dst.addfile(info,io.BytesIO(data))
            count+=1
    return count + 1


def build_icon(resources: Path, scratch: Path):
    """Same icon as the in-game FSR 4 panel (tools/crossover/panel_app.mm)."""
    sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()
    panel = scratch / "panel"
    run(["clang++", "-O2", "-fobjc-arc", "-std=c++17", "-arch", "arm64", f"-mmacosx-version-min={MIN_MACOS}",
         "-isysroot", sdk, ROOT / "tools/crossover/panel_app.mm",
         "-framework", "Foundation", "-framework", "AppKit", "-framework", "QuartzCore", "-o", panel])
    iconset = scratch / "AppIcon.iconset"
    iconset.mkdir()
    run([panel, "--make-icon", iconset])
    write_icon(iconset, resources / "AppIcon.icns")


def write_icon(iconset: Path, output: Path):
    # PNG-backed ICNS chunks also work on headless builders where iconutil
    # rejects the iconset despite every expected PNG being present.
    def chunk(tag, data):
        return struct.pack(">4sI", tag, len(data) + 8) + data

    images = []
    for size, normal, retina in [(16, b"icp4", b"ic11"), (32, b"icp5", b"ic12"),
                                 (128, b"ic07", b"ic13"), (256, b"ic08", b"ic14"),
                                 (512, b"ic09", b"ic10")]:
        for suffix, code in [("", normal), ("@2x", retina)]:
            images.append(chunk(code, (iconset / f"icon_{size}x{size}{suffix}.png").read_bytes()))
    output.write_bytes(chunk(b"icns", b"".join(images)))


def info_plist(version: str) -> str:
    short = version.lstrip("v")
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>{APP_NAME}</string>
  <key>CFBundleDisplayName</key><string>{APP_NAME}</string>
  <key>CFBundleExecutable</key><string>{APP_NAME}</string>
  <key>CFBundleIdentifier</key><string>{BUNDLE_ID}</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>FSR4Runtime</key><dict>
    <key>SchemaVersion</key><integer>1</integer>
    <key>LiveABI</key><integer>2</integer>
    <key>Root</key><string>Contents/Resources/NativeRuntime</string>
    <key>Library</key><string>libfsr4hook.dylib</string>
    <key>iOS</key><dict>
      <key>Library</key><string>Contents/Resources/NativeRuntime/iOS/libfsr4.a</string>
      <key>Headers</key><string>Contents/Resources/NativeRuntime/iOS/include/live</string>
      <key>MinimumOSVersion</key><string>26.0</string>
      <key>Architecture</key><string>arm64</string>
      <key>Resources</key><string>Contents/Resources/NativeRuntime/iOS/Resources</string>
    </dict>
    <key>Profiles</key><array><string>exact-fast</string><string>int8-lite</string></array>
  </dict>
  <key>CFBundleShortVersionString</key><string>{short}</string>
  <key>CFBundleVersion</key><string>{short}</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundleDevelopmentRegion</key><string>en</string>
  <key>CFBundleLocalizations</key><array><string>en</string><string>ru</string></array>
  <key>LSApplicationCategoryType</key><string>public.app-category.utilities</string>
  <key>LSMinimumSystemVersion</key><string>{MIN_MACOS}</string>
  <key>LSArchitecturePriority</key><array><string>arm64</string></array>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSHumanReadableCopyright</key><string>MIT License. AMD FSR is a trademark of AMD.</string>
</dict></plist>
"""


def macro_plugin_args() -> list:
    """Xcode's Swift 6.4 driver may omit the platform macro plugins (@State)."""
    xcode = Path(subprocess.check_output(["xcode-select", "-p"], text=True).strip())
    plugins = xcode / "Platforms/MacOSX.platform/Developer/usr/lib/swift/host/plugins"
    return ["-plugin-path", str(plugins)] if plugins.is_dir() else []


def override_manifest(version: str):
    # Paths are relative to the registered provider, independent of the Mac app.
    return {
        "schemaVersion": 1,
        "id": "io.github.uzenupozitiv4ik.fsr4-native-macos",
        "name": "AMD FSR 4",
        "version": version.lstrip("v"),
        "kind": "manager",
        "overrides": ["temporal-upscaling"],
        "ios": {
            "staticLibrary": "iOS/libfsr4.a",
            "headers": "iOS/include/live",
            "architecture": "arm64",
            "minimumOSVersion": "26.0",
            "overrides": ["temporal-upscaling"],
            "api": "fsr4-live-v2",
            "resources": "iOS/Resources",
            "models": [
                {"id": "int8-lite", "name": "FSR 4 Lite"},
                {"id": "exact-fast", "name": "FSR 4 Full"},
                {"id": "int8-lite-lossy", "name": "FSR 4 Lite RG"},
                {"id": "lossy2", "name": "FSR 4 Full RG"},
            ],
        },
    }


def package_override(runtime: Path, version: str):
    manifest = override_manifest(version)
    (runtime / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (runtime / "libMetalFXOverride.dylib").symlink_to("libfsr4hook.dylib")

    # Hosts require a local library in each provider. Share the larger shader assets.
    anr = runtime.with_name(runtime.name + "ANR")
    anr.mkdir()
    manifest["overrides"].append("frame-generation")
    (anr / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.copy2(runtime / "libfsr4hook.dylib", anr / "libMetalFXOverride.dylib")
    for folder in ("build", "src", "third_party", "iOS"):
        (anr / folder).symlink_to(Path("..") / runtime.name / folder)


def package_anr(resources: Path):
    shutil.copyfile(ROOT / "tools/anr/README.md", resources / "ANR-README.txt")


def build_native(contents: Path, version: str):
    """Generate the shared universal runtime and Steam's per-game launch helper."""
    from itertools import product
    helper = contents / "Helpers" / "FSR4Steam"
    helper.parent.mkdir()
    run(["xcrun", "clang", "-O2", "-fobjc-arc", "-arch", "arm64", f"-mmacosx-version-min={MIN_MACOS}",
         "-framework", "Foundation", "-framework", "Metal", "-framework", "MetalFX",
         HERE / "TemporalProbe.m", "-o", helper.parent / "TemporalProbe"])
    run(["xcrun", "swiftc", "-O", "-swift-version", "6", "-target", f"arm64-apple-macos{MIN_MACOS}",
         HERE / "Sources/NativeLaunch.swift", HERE / "Sources/GameSigning.swift", HERE / "Steam/main.swift", "-o", helper])
    # The native MetalFX bridge defaults to linear colour. Cover every
    # depth, motion resolution, jitter and auto-exposure combination.
    variants = [f"{d},{m},{j},0,{e}" for d, m, j, e in product(range(2), repeat=4)]
    run([sys.executable, ROOT / "tools/native/build_runtime.py", contents / "Resources/NativeRuntime",
         "--presets", "normal", "ultraperformance", "--variants", *variants])


def build_app(version: str, rev: str, out: Path) -> Path:
    app = out / f"{APP_NAME}.app"
    if app.exists():
        shutil.rmtree(app)
    macos = app / "Contents" / "MacOS"
    resources = app / "Contents" / "Resources"
    macos.mkdir(parents=True)
    resources.mkdir(parents=True)
    run(["xcrun", "swiftc", "-O", "-parse-as-library", "-swift-version", "6",
         *macro_plugin_args(), "-target", f"arm64-apple-macos{MIN_MACOS}", *SOURCES, "-o", macos / APP_NAME])
    (app / "Contents" / "Info.plist").write_text(info_plist(version))
    for lproj in sorted(HERE.glob("Resources/*.lproj")):
        shutil.copytree(lproj, resources / lproj.name)
    with tempfile.TemporaryDirectory() as scratch:
        build_icon(resources, Path(scratch))
    build_native(app / "Contents", version)
    run([sys.executable, ROOT / "tools/native/build_ios.py", resources / "NativeRuntime/iOS",
         "--runtime", resources / "NativeRuntime"])
    package_override(resources / "NativeRuntime", version)
    package_anr(resources)
    commit = subprocess.check_output(["git", "rev-parse", "--short", rev], cwd=ROOT, text=True).strip()
    count = build_payload(rev, resources / "payload.tar.gz")
    commit += "-" + hashlib.sha256(b"".join((ROOT / name).read_bytes() for name in MODE_SOURCES)).hexdigest()[:12]
    (resources / "payload.json").write_text(json.dumps({"version": version, "commit": commit}) + "\n")
    print(f"payload: {count} files from {commit}, "
          f"{(resources / 'payload.tar.gz').stat().st_size / 1e6:.1f} MB")
    # Ad-hoc signature: required to run on Apple Silicon. Not notarized.
    run(["codesign", "--force", "--sign", "-", "--timestamp=none", app])
    run(["codesign", "--verify", "--strict", app])
    return app


def build_dmg(app: Path, version: str, out: Path) -> Path:
    dmg = out / f"FSR4-Installer-{version}.dmg"
    if dmg.exists():
        dmg.unlink()
    with tempfile.TemporaryDirectory() as scratch:
        stage = Path(scratch) / APP_NAME
        stage.mkdir()
        run(["ditto", app, stage / app.name])
        os.symlink("/Applications", stage / "Applications")
        run(["hdiutil", "create", "-volname", APP_NAME, "-srcfolder", stage,
             "-fs", "HFS+", "-format", "ULFO", "-ov", dmg])
    print(f"{dmg}: {dmg.stat().st_size / 1e6:.1f} MB")
    return dmg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("version")
    p.add_argument("--rev", default="HEAD")
    p.add_argument("--out", default=str(ROOT / "dist" / "release"))
    p.add_argument("--dmg", action="store_true", help="also build FSR4-Installer-<version>.dmg")
    args = p.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    app = build_app(args.version, args.rev, out)
    print(app)
    if args.dmg:
        build_dmg(app, args.version, out)


if __name__ == "__main__":
    main()
