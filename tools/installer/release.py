#!/usr/bin/env python3
"""Build and verify a local manager release from a clean Git checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import posixpath
import subprocess
import sys
import tempfile
import zipfile

import build_app as installer
import updates

ROOT = installer.ROOT


def run(*args):
    print("+", *args, flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def revision():
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise SystemExit("Release builds require a clean checkout. Use build_app.py for development.")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def check_payload(app, crossover, version):
    resources = app / "Contents/Resources"
    for suffix in ("", "ANR"):
        provider = resources / ("MFXSwitch" + suffix)
        expected = installer.mfxswitch_manifest(version, release=True)
        if suffix:
            expected["overrides"].append("frame-generation")
        if json.loads((provider / "manifest.json").read_text()) != expected:
            raise ValueError(f"Unexpected provider metadata in {provider}")
        lib = (provider / "lib/libMFXSwitch.dylib").resolve(strict=True)
        if lib != (app / "Contents/Frameworks/libMFXSwitch.dylib").resolve(strict=True):
            raise ValueError(f"Unexpected library target in {provider}")
        archs = subprocess.check_output(["lipo", "-archs", lib], text=True).split()
        if not {"arm64", "x86_64"}.issubset(archs):
            raise ValueError(f"Missing Mac architecture in {lib} ({archs})")
        run("codesign", "--verify", "--strict", "--all-architectures", lib)
    if (resources / "CrossOver/fsr4-bottle").exists():
        raise ValueError("Standalone installer included in the app")
    probe = resources / "CrossOver/dlopen_test"
    probe_archs = subprocess.check_output(["lipo", "-archs", probe], text=True).split()
    if not {"arm64", "x86_64"}.issubset(probe_archs):
        raise ValueError(f"Missing loader probe architecture in {probe} ({probe_archs})")
    for name in ("FSR4 Panel.app", "dlopen_test"):
        run("codesign", "--verify", "--strict", resources / "CrossOver" / name)
    with zipfile.ZipFile(crossover) as archive:
        # Check the entry points as read from the distributed archive.
        members = set(archive.namelist())
        for page in ("INSTALL.md", "tools/crossover/INSTALL.md", "README.md", "docs/GUIDE.md"):
            name = f"{crossover.stem}/{page}"
            for link in re.findall(r"\]\(([^\s)]+)\)", archive.read(name).decode()):
                target = link.partition("#")[0]
                if target and "://" not in target:
                    path = posixpath.normpath(posixpath.join(posixpath.dirname(name), target))
                    if path not in members:
                        raise ValueError(f"Broken CrossOver ZIP link in {page}: {link}")
        cli = archive.getinfo(f"{crossover.stem}/CrossOver/fsr4-bottle")
        if not (cli.external_attr >> 16) & 0o111:
            raise ValueError("Standalone installer is not executable")
        for relative in installer.package_release.prebuilt_files(resources):
            source = resources / relative
            info = archive.getinfo(f"{crossover.stem}/{relative}")
            if archive.read(info) != source.read_bytes() or (info.external_attr >> 16 ^ source.stat().st_mode) & 0o111:
                raise ValueError(f"CrossOver file differs at {relative}")


def check_provider_zip(archive, expected):
    with zipfile.ZipFile(archive) as package:
        for folder in ("MFXSwitch", "MFXSwitchANR"):
            path = f"{installer.APP_NAME}.app/Contents/Resources/{folder}/manifest.json"
            actual = json.loads(package.read(path)).get("id")
            if actual != expected:
                raise ValueError(f"{folder} has provider ID {actual!r}, expected {expected!r}. "
                                 f"{installer.provider_help(expected)} Rebuild before publishing.")


def release_tag(version):
    return "crossover-v" + version.lstrip("v")


def release(version, out):
    expected = installer.provider_id(release=True)
    print("Release provider:", expected, flush=True)
    commit = revision()
    # A fork builds without an update feed, so it needs no key.
    key = updates.signing_key() if installer.update_keys(release=True) else None
    # Fail before compiling if the local Lite import is missing or stale.
    try:
        installer.package_release.model_payload()
    except FileNotFoundError as error:
        raise SystemExit("Import the Lite model and shaders first. See docs/NATIVE_RUNTIME.md. "
                         f"Missing {error.filename}") from error
    run("xcrun", "--sdk", "iphoneos", "--show-sdk-path")
    run("make", "test-installer")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        app = installer.build_app(version, commit, stage, release=True)
        launcher = stage / f"FSR4-Mac-{version}.zip"
        run("ditto", "-c", "-k", "--keepParent", app, launcher)
        check_provider_zip(launcher, expected)
        run("ditto", "-x", "-k", launcher, stage / "extracted")
        extracted = stage / "extracted" / app.name
        run("codesign", "--verify", "--deep", "--strict", extracted)
        run(sys.executable, ROOT / "tools/crossover/package_release.py", version,
            "--rev", commit, "--out", stage, "--prebuilt", extracted / "Contents/Resources")
        crossover = stage / f"fsr4-mac-{version}-crossover.zip"
        check_payload(extracted, crossover, version)
        run("bash", "tests/installer/mfxswitch/test.sh", extracted)
        dmg = installer.build_dmg(app, version, stage)
        run("hdiutil", "verify", dmg)
        if revision() != commit:
            raise SystemExit("Git revision changed during the build")
        artifacts = [dmg, launcher, crossover]
        sums = stage / "SHA256SUMS"
        sums.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                                for p in artifacts))
        if key:
            feed = stage / updates.FEED_NAME
            feed.write_text(updates.signed_feed(
                key, repository=updates.config()["repository"], tag=release_tag(version), version=version,
                bundle_id=installer.BUNDLE_ID, minimum_system=installer.MIN_MACOS, archive=launcher))
            sums = [sums, feed]
        else:
            sums = [sums]
        for path in [*artifacts, *sums]:
            path.replace(out / path.name)
    print(f"Verified {version} from {commit} in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="Release version such as v4.5")
    parser.add_argument("--out", type=Path, default=ROOT / "dist/release")
    parser.add_argument("--check-repo", metavar="OWNER/REPO",
                        help="verify the existing Mac ZIP against the intended GitHub destination")
    args = parser.parse_args()
    if not re.fullmatch(r"v?\d+\.\d+(?:\.\d+)?", args.version):
        parser.error("Use a numeric version such as v4.5 or v4.5.1")
    try:
        if args.check_repo:
            archive = args.out / f"FSR4-Mac-{args.version}.zip"
            expected = installer.repository_id(args.check_repo)
            check_provider_zip(archive, expected)
            print(f"{archive}: verified {expected}")
        else:
            release(args.version, args.out.resolve())
    except (ValueError, KeyError, zipfile.BadZipFile) as error:
        parser.error(str(error))
