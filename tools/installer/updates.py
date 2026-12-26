#!/usr/bin/env python3
"""Sign the update feed that installed copies of FSR4Mac check.

The public key and the repository live in update.json. The private key stays in
the maintainer's login keychain. Without it, installed copies reject an update,
even one published from the project's own GitHub account.

  python3 tools/installer/updates.py create-key   # once per project
  python3 tools/installer/updates.py check-key    # does this Mac have the key?
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "update.json"
FEED_NAME = "FSR4Mac-update.json"
KEYCHAIN_ACCOUNT = "FSR4Mac"
KEYCHAIN_SERVICE = "org.fsr4mac.update-signing"


def config():
    return json.loads(CONFIG.read_text())


def feed_url(repository):
    return f"https://github.com/{repository}/releases/latest/download/{FEED_NAME}"


def signer(command, text=""):
    with tempfile.TemporaryDirectory() as folder:
        tool = Path(folder) / "UpdateSigner"
        subprocess.run(["xcrun", "swiftc", HERE / "UpdateSigner.swift", "-o", tool], check=True)
        return subprocess.run([tool, command], input=text, text=True, capture_output=True, check=True).stdout.strip()


def private_key():
    result = subprocess.run(["security", "find-generic-password", "-a", KEYCHAIN_ACCOUNT, "-s", KEYCHAIN_SERVICE, "-w"],
                            text=True, capture_output=True)
    return result.stdout.strip() if result.returncode == 0 else None


def signing_key():
    """The private key, checked against the public key that shipped apps trust."""
    key = private_key()
    if key is None:
        raise ValueError("The update signing key is not in this Mac's keychain. Restore it from your backup.")
    if signer("public", key) != config()["publicKey"]:
        raise ValueError(f"The keychain key does not match {CONFIG.name}. Installed copies would reject the update.")
    return key


def create_key(repository):
    if private_key() is not None:
        raise ValueError("A signing key already exists. Replacing it would cut off every installed copy from updates.")
    key = signer("generate")
    # security reads the command from stdin, so the key never shows up in the process list.
    subprocess.run(["security", "-i"], text=True, check=True, capture_output=True, input=(
        f'add-generic-password -a {KEYCHAIN_ACCOUNT} -s {KEYCHAIN_SERVICE} -l "FSR4Mac update signing key" -w "{key}"\n'))
    if private_key() != key:
        raise ValueError("The keychain did not store the key.")
    CONFIG.write_text(json.dumps({"repository": repository, "publicKey": signer("public", key)}, indent=2) + "\n")


def signed_feed(key, *, repository, tag, version, bundle_id, minimum_system, archive):
    """FSR4Mac-update.json: the release description and its signature."""
    release = {
        "bundleID": bundle_id,
        "version": version.lstrip("v"),
        "minimumSystem": minimum_system,
        "archive": f"https://github.com/{repository}/releases/download/{tag}/{archive.name}",
        "size": archive.stat().st_size,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "notes": f"https://github.com/{repository}/releases/tag/{tag}",
    }
    return signer("sign", key + "\n" + json.dumps(release)) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("create-key").add_argument("--repository", required=True, metavar="OWNER/REPO")
    commands.add_parser("check-key")
    args = parser.parse_args()
    try:
        if args.command == "create-key":
            create_key(args.repository)
            print(f"Key saved in the keychain as {KEYCHAIN_SERVICE}. Back it up: without it nobody can publish updates.")
        else:
            signing_key()
            print("The signing key is available and matches update.json")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
