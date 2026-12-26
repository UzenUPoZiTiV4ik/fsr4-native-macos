#!/usr/bin/env python3
"""Build FSR4Mac with a prebuilt CrossOver installer and shared Mac runtime."""

import argparse
import plistlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "tools" / "crossover")]
import package_release  # noqa: E402
import updates  # noqa: E402

APP_NAME = "FSR4Mac"
BUNDLE_ID = "org.fsr4mac.installer"
MIN_MACOS = "26.0"
SOURCES = sorted((HERE / "Sources").glob("*.swift"))


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd))
    subprocess.check_call([str(c) for c in cmd], **kw)


def build_crossover(resources: Path, scratch: Path):
    """Ship the panel and optional Intel loader probe. Reuse the panel icon."""
    sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()
    tools = resources / "CrossOver"
    app = tools / "FSR4 Panel.app"
    panel = app / "Contents/MacOS/FSR4 Panel"
    panel.parent.mkdir(parents=True)
    icons = app / "Contents/Resources"
    icons.mkdir()
    (app / "Contents/Info.plist").write_bytes(plistlib.dumps(dict(
        CFBundleName="FSR4 Panel", CFBundleExecutable="FSR4 Panel",
        CFBundleIdentifier="org.fsr4mac.panel", CFBundlePackageType="APPL",
        CFBundleVersion="1", CFBundleShortVersionString="1.0",
        CFBundleIconFile="icon", LSMinimumSystemVersion=MIN_MACOS)))

    run(["clang++", "-O2", "-fobjc-arc", "-std=c++17", "-arch", "arm64", f"-mmacosx-version-min={MIN_MACOS}",
         "-isysroot", sdk, ROOT / "tools/crossover/panel_app.mm",
         "-framework", "Foundation", "-framework", "AppKit", "-framework", "QuartzCore", "-o", panel])
    iconset = scratch / "AppIcon.iconset"
    iconset.mkdir()
    run([panel, "--make-icon", iconset])
    write_icon(iconset, resources / "AppIcon.icns")
    shutil.copyfile(resources / "AppIcon.icns", icons / "icon.icns")
    probe = tools / "dlopen_test"
    run(["xcrun", "clang", "-arch", "arm64", "-arch", "x86_64", ROOT / "tools/crossover/dlopen_test.c", "-o", probe])
    panelProbe = app / "Contents/Helpers/TemporalProbe"
    panelProbe.parent.mkdir()
    shutil.copy2(resources.parent / "Helpers/TemporalProbe", panelProbe)
    for binary in (app, probe):
        run(["codesign", "--force", "--sign", "-", "--timestamp=none", binary])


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


def update_keys(*, release: bool) -> str:
    """Only the project's own releases follow its update feed. Forks and local builds do not."""
    source = updates.config()
    if not release or provider_id(release=True) != repository_id(source["repository"]):
        return ""
    return (f"\n  <key>FSR4UpdateFeed</key><string>{updates.feed_url(source['repository'])}</string>"
            f"\n  <key>FSR4UpdateKey</key><string>{source['publicKey']}</string>")


def info_plist(version: str, *, release: bool = False) -> str:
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
      <key>Library</key><string>Contents/Resources/MFXSwitch/iOS/lib/libMFXSwitch.a</string>
      <key>Headers</key><string>Contents/Resources/MFXSwitch/iOS/include</string>
      <key>MinimumOSVersion</key><string>26.0</string>
      <key>Architecture</key><string>arm64</string>
      <key>Resources</key><string>Contents/Resources/MFXSwitch/iOS/Resources</string>
    </dict>
    <key>Profiles</key><array><string>exact-fast</string><string>int8-lite</string></array>
  </dict>
  <key>CFBundleShortVersionString</key><string>{short}</string>
  <key>CFBundleVersion</key><string>{short}</string>{update_keys(release=release)}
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


# Assigned in docs/MFXSWITCH.md. A prefix alone does not establish an assignment.
FSR_FULL = "mfx.amd.fsr.4.1.1"
FSR_LITE = "mfx.amd.fsr.4.1.2"
WELL_KNOWN_UPSCALERS = frozenset({FSR_FULL, FSR_LITE})


def validate_upscaler_models(models):
    for model in models:
        identifier = model["id"]
        if identifier.startswith("mfx.") and identifier not in WELL_KNOWN_UPSCALERS:
            raise ValueError(f"Unassigned well-known upscaler ID: {identifier}")
        if "derivedFrom" in model:
            base = model["derivedFrom"]
            if not isinstance(base, str) or base not in WELL_KNOWN_UPSCALERS or base == identifier:
                raise ValueError(f"Invalid derivedFrom for {identifier}: {base!r}")


def git_value(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True)
    return result.stdout.strip() if result.returncode == 0 else None


def github_repository(url):
    match = re.fullmatch(
        r"(?:(?:https?|ssh|git)://(?:[^/]+@)?github[.]com(?::[0-9]+)?/|git@github[.]com:)"
        r"([^/]+/[^/]+?)(?:[.]git)?/?", url or "", re.IGNORECASE)
    return match.group(1) if match else None


def repository_id(repo):
    if not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("Expected a GitHub repository in OWNER/REPO format.")
    return "io.github." + repo.lower().replace("/", ".")


def local_release_repository():
    # Git falls back to the fetch URL when no separate push URL is configured.
    urls = git_value("remote", "get-url", "--push", "--all", "origin")
    if not urls or len(urls.splitlines()) != 1:
        return None
    target = github_repository(urls)
    upstream = github_repository(git_value("remote", "get-url", "upstream"))
    if upstream:
        return target if target and target.lower() != upstream.lower() else None
    if git_value("config", "--get", "remote.origin.pushurl"):
        return target
    return None


def local_provider_id():
    # Read only the literal ID. Never source the file or export unrelated values.
    try:
        lines = (ROOT / ".env.local").read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None
    value = None
    for line in lines:
        key, sep, raw = line.strip().removeprefix("export ").partition("=")
        if key.strip() != "MFXSWITCH_PROVIDER_ID":
            continue
        if not sep or value is not None:
            raise ValueError("Use one MFXSWITCH_PROVIDER_ID=... assignment in .env.local.")
        value = raw.strip()
        if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
            value = value[1:-1]
    return value


def provider_help(expected="io.github.owner.repo"):
    return ("Check git remote -v. Point origin at the fork and upstream at the original repository. "
            "If origin is the only remote and points to the original, run "
            "'git remote rename origin upstream' then "
            "'git remote add origin https://github.com/OWNER/REPO.git'. "
            f"Alternatively, set MFXSWITCH_PROVIDER_ID={expected} in .env.local at the checkout root.")


def provider_id(*, release: bool):
    base = os.environ.get("MFXSWITCH_PROVIDER_ID")
    if base is None and "GITHUB_REPOSITORY" not in os.environ:
        base = local_provider_id()
    # GH_REPO is an explicit publication target, including when cross-publishing in CI.
    destination = os.environ.get("GH_REPO") if release else None
    if destination is not None:
        expected = repository_id(destination)
        if base is not None and base != expected:
            raise ValueError(f"MFXSWITCH_PROVIDER_ID conflicts with GH_REPO={destination}. "
                             f"Remove the conflicting override from the environment or .env.local. {provider_help(expected)}")
        base = expected
    if base is None:
        repo = os.environ.get("GITHUB_REPOSITORY")
        if repo is None and release:
            repo = local_release_repository()
        if repo is None and not release:
            repo = github_repository(git_value("remote", "get-url", "origin"))
        if repo is not None:
            base = repository_id(repo)
        elif release:
            raise ValueError("Cannot confirm the MFXSwitch release destination. " + provider_help())
        else:
            # Stable per checkout, including source trees without a GitHub remote.
            base = "local." + str(uuid.uuid5(uuid.NAMESPACE_URL, ROOT.resolve().as_uri()))
    identifier = base if release else base + ".local"
    if len(identifier) > 255 or not re.fullmatch(r"[A-Za-z0-9_-]+(?:[.][A-Za-z0-9_-]+)+", base):
        raise ValueError("Invalid MFXSwitch provider ID. Set MFXSWITCH_PROVIDER_ID to a reverse-domain ID.")
    return identifier


def mfxswitch_manifest(version: str, *, release: bool = False):
    # FSR4Mac currently offers the same four models on both platforms.
    models = [
        {"id": FSR_LITE, "name": "FSR 4 Lite"},
        {"id": FSR_FULL, "name": "FSR 4 Full"},
        {"id": "int8-lite-lossy", "name": "FSR 4 Lite RG", "derivedFrom": FSR_LITE},
        {"id": "lossy2", "name": "FSR 4 Full RG", "derivedFrom": FSR_FULL},
    ]
    validate_upscaler_models(models)
    return {
        "schemaVersion": 1,
        "id": provider_id(release=release),
        "name": APP_NAME,
        "version": version.lstrip("v"),
        "kind": "manager",
        "overrides": ["temporal-upscaling"],
        "api": "mfxswitch-v1",
        "upscalerModels": models,
        "ios": {
            "minimumOSVersion": "26.0",
            "overrides": ["temporal-upscaling"],
            "api": "mfxswitch-v1",
            "upscalerModels": [model.copy() for model in models],
        },
    }


def package_mfxswitch(runtime: Path, manifest: dict):
    resources = runtime.parent
    frameworks = resources.parent / "Frameworks"
    frameworks.mkdir(exist_ok=True)
    library = frameworks / "libMFXSwitch.dylib"
    hook = runtime / "libfsr4hook.dylib"
    hook.rename(library)
    hook.symlink_to("../../Frameworks/libMFXSwitch.dylib")

    provider = resources / "MFXSwitch"
    provider.mkdir()
    (runtime / "iOS").rename(provider / "iOS")
    (provider / "include").mkdir()
    shutil.copyfile(ROOT / "src/live/mfxswitch.h", provider / "include/mfxswitch.h")
    for suffix in ("", "ANR"):
        folder = resources / ("MFXSwitch" + suffix)
        if suffix:
            folder.mkdir()
            manifest = {**manifest, "overrides": [*manifest["overrides"], "frame-generation"]}
            for shared in ("include", "iOS"):
                (folder / shared).symlink_to(Path("../MFXSwitch") / shared)
        (folder / "lib").mkdir()
        (folder / "lib/libMFXSwitch.dylib").symlink_to("../../../Frameworks/libMFXSwitch.dylib")
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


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
    # 16:10 Retina displays reach 3456x2232, which no longer fits the 2160 tier.
    tiers = ["1080", "2160", "4320"]
    run([sys.executable, ROOT / "tools/native/build_runtime.py", contents / "Resources/NativeRuntime",
         "--profiles", "exact-fast", "int8-lite", "int8-lite-pixfix",
         "--tiers", *tiers, "--presets", "normal", "ultraperformance", "--variants", *variants])


def build_app(version: str, rev: str, out: Path, *, release: bool = False) -> Path:
    if rev != "HEAD" and subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip() != rev:
        raise ValueError("Check out the requested revision before building the manager")
    manifest = mfxswitch_manifest(version, release=release)
    print("MFXSwitch provider:", manifest["id"])
    app = out / f"{APP_NAME}.app"
    if app.exists():
        shutil.rmtree(app)
    macos = app / "Contents" / "MacOS"
    resources = app / "Contents" / "Resources"
    macos.mkdir(parents=True)
    resources.mkdir(parents=True)
    run(["xcrun", "swiftc", "-O", "-parse-as-library", "-swift-version", "6",
         *macro_plugin_args(), "-target", f"arm64-apple-macos{MIN_MACOS}", *SOURCES, "-o", macos / APP_NAME])
    (app / "Contents" / "Info.plist").write_text(info_plist(version, release=release))
    for lproj in sorted(HERE.glob("Resources/*.lproj")):
        shutil.copytree(lproj, resources / lproj.name)
    build_native(app / "Contents", version)
    with tempfile.TemporaryDirectory() as scratch:
        build_crossover(resources, Path(scratch))
    run([sys.executable, ROOT / "tools/native/build_ios.py", resources / "NativeRuntime/iOS",
         "--runtime", resources / "NativeRuntime"])
    package_mfxswitch(resources / "NativeRuntime", manifest)
    package_anr(resources)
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
