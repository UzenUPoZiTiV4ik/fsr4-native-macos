import base64
import json
import os
from pathlib import Path
import plistlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/installer"))
import build_app
import release


class ProviderIDTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for change in (patch.object(build_app, "ROOT", self.root),
                       patch.dict(os.environ, {"PATH": os.environ["PATH"], "HOME": temp.name}, clear=True)):
            change.start()
            self.addCleanup(change.stop)
        self.git("init", "-q")
        self.git("remote", "add", "origin", "https://github.com/Original/Project.git")

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.root, check=True)

    def identifier(self, release=True):
        return build_app.mfxswitch_manifest("4.8", release=release)["id"]

    def test_fetch_only(self):
        self.assertEqual(self.identifier(False), "io.github.original.project.local")
        with self.assertRaisesRegex(ValueError, "git remote rename origin upstream"):
            self.identifier()

    def test_fork_remotes(self):
        self.git("remote", "rename", "origin", "upstream")
        self.git("remote", "add", "origin", "git@github.com:Fork/Project.git")
        self.assertEqual(self.identifier(), "io.github.fork.project")
        self.assertEqual(self.identifier(False), "io.github.fork.project.local")
        self.git("remote", "set-url", "--push", "origin", "git@github.com:original/project.git")
        with self.assertRaises(ValueError):
            self.identifier()

    def test_explicit_push_destination(self):
        self.git("remote", "set-url", "--push", "origin", "git@github.com:Fork/Project.git")
        self.assertEqual(self.identifier(), "io.github.fork.project")
        self.assertEqual(self.identifier(False), "io.github.original.project.local")
        self.git("remote", "set-url", "--add", "--push", "origin", "git@github.com:Other/Project.git")
        with self.assertRaises(ValueError):
            self.identifier()

    def test_environment(self):
        os.environ["GITHUB_REPOSITORY"] = "NewOwner/Fork"
        self.assertEqual(self.identifier(), "io.github.newowner.fork")
        os.environ["MFXSWITCH_PROVIDER_ID"] = "org.example.original"
        self.assertEqual(self.identifier(), "org.example.original")
        self.assertEqual(self.identifier(False), "org.example.original.local")
        os.environ["GH_REPO"] = "Fork/Project"
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.identifier()
        del os.environ["MFXSWITCH_PROVIDER_ID"]
        self.assertEqual(self.identifier(), "io.github.fork.project")

    def test_checkout_override(self):
        (self.root / ".env.local").write_text(
            '# local settings\nOTHER=value\nMFXSWITCH_PROVIDER_ID="io.github.fork.project"\n')
        self.assertEqual(self.identifier(), "io.github.fork.project")
        self.assertEqual(self.identifier(False), "io.github.fork.project.local")
        self.assertNotIn("OTHER", os.environ)
        os.environ["GH_REPO"] = "Other/Project"
        with self.assertRaisesRegex(ValueError, r"MFXSWITCH_PROVIDER_ID=io.github.other.project in .env.local"):
            self.identifier()
        os.environ["MFXSWITCH_PROVIDER_ID"] = "io.github.other.project"
        self.assertEqual(self.identifier(), "io.github.other.project")

    def test_ci_ignores_checkout_override(self):
        (self.root / ".env.local").write_text("MFXSWITCH_PROVIDER_ID=io.github.stale.project")
        os.environ["GITHUB_REPOSITORY"] = "CI/Project"
        self.assertEqual(self.identifier(), "io.github.ci.project")

    def test_bad_checkout_override(self):
        for value in ("", "../unsafe", "a.b\nMFXSWITCH_PROVIDER_ID=c.d", "$(touch marker)"):
            (self.root / ".env.local").write_text("MFXSWITCH_PROVIDER_ID=" + value)
            with self.assertRaises(ValueError):
                self.identifier()

    def test_no_remote(self):
        self.git("remote", "remove", "origin")
        first = self.identifier(False)
        self.assertRegex(first, r"^local\.[a-f0-9-]+\.local$")
        self.assertEqual(first, self.identifier(False))
        with self.assertRaises(ValueError):
            self.identifier()

    def test_invalid_override(self):
        for value in ("", "no-domain", "../other", "a..b", "a.b\n", "a." + "x" * 254):
            os.environ["MFXSWITCH_PROVIDER_ID"] = value
            with self.assertRaises(ValueError):
                self.identifier()

    def test_update_feed_only_in_project_releases(self):
        project = build_app.updates.config()["repository"]
        os.environ["GH_REPO"] = project
        plist = plistlib.loads(build_app.info_plist("v5.3", release=True).encode())
        self.assertEqual(plist["FSR4UpdateFeed"], f"https://github.com/{project}/releases/latest/download/FSR4Mac-update.json")
        self.assertEqual(len(base64.b64decode(plist["FSR4UpdateKey"], validate=True)), 32)
        self.assertEqual(plist["CFBundleShortVersionString"], "5.3")
        self.assertNotIn("FSR4UpdateFeed", build_app.info_plist("v5.3"))
        os.environ["GH_REPO"] = "Fork/Project"
        self.assertNotIn("FSR4UpdateFeed", build_app.info_plist("v5.3", release=True))

    def test_zip_checks_both_providers(self):
        archive = self.root / "app.zip"
        expected = "io.github.fork.project"
        for second in (expected, expected + ".local", "io.github.original.project"):
            with zipfile.ZipFile(archive, "w") as package:
                for suffix, identifier in (("", expected), ("ANR", second)):
                    package.writestr(f"FSR4Mac.app/Contents/Resources/MFXSwitch{suffix}/manifest.json",
                                     json.dumps({"id": identifier}))
            if second == expected:
                release.check_provider_zip(archive, expected)
            else:
                with self.assertRaisesRegex(ValueError, r"MFXSwitchANR.*git remote rename.*\.env\.local"):
                    release.check_provider_zip(archive, expected)


if __name__ == "__main__":
    unittest.main()
