import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from neuron_ripper import storage
from neuron_ripper.models.checkpoints.fingerprint import local_checkpoint_sha256
from neuron_ripper.models.checkpoints.install import install_snapshot

FILES = {"config.json": b'{"model_type":"qwen2"}\n', "model.safetensors": b"\x00\x01tiny\xff"}
DIGEST = "b073899e38c4e87489f4d2416a989756a31a2076074b1cf9d3bb1b83aaa3a97e"


class ProjectLayoutTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "original"
        self.source.mkdir()
        self.contents = {**FILES, "LICENSE": b"fixture license", "unrelated.md": b"ignore me"}
        for name, data in self.contents.items():
            (self.source / name).write_bytes(data)
        self.archive = self.root / "model.zip"
        with ZipFile(self.archive, "w") as archive:
            for name, data in self.contents.items():
                archive.writestr("model-folder/" + name, data)

    def test_install_directory_and_zip_publish_the_same_files(self):
        for source in (self.source, self.archive):
            with self.subTest(source=source.name):
                destination = self.root / "weights" / source.name / "rev"
                actual = install_snapshot(source, destination, files=tuple(FILES), expected_hash=DIGEST)
                self.assertEqual(actual, destination)
                self.assertEqual({f.name: f.read_bytes() for f in destination.iterdir()},
                                 {**FILES, "LICENSE": self.contents["LICENSE"]})
                self.assertEqual(list(destination.parent.iterdir()), [destination])

    def test_repeated_install_preserves_existing_snapshot(self):
        destination = self.root / "installed"
        install_snapshot(self.archive, destination, files=tuple(FILES), expected_hash=DIGEST)
        # A read-only consumer may keep notes alongside the verified model files.
        note = destination / "provenance.md"
        note.write_bytes(b"first installation")
        returned = install_snapshot(self.source, destination, files=tuple(FILES), expected_hash=DIGEST)
        self.assertEqual(returned, destination)
        self.assertEqual(note.read_bytes(), b"first installation")

    def test_hash_failure_does_not_publish_or_leave_staging_files(self):
        for source in (self.source, self.archive):
            with self.subTest(source=source.name):
                destination = self.root / "weights" / source.name / "rev"
                with self.assertRaises(ValueError):
                    install_snapshot(source, destination, files=tuple(FILES), expected_hash="0" * 64)
                self.assertEqual(list(destination.parent.iterdir()), [])

    def test_occupied_destination_is_preserved(self):
        destination = self.root / "weights" / "other"
        destination.mkdir(parents=True)
        (destination / "config.json").write_bytes(b"existing checkpoint")
        with self.assertRaises(FileExistsError):
            install_snapshot(self.archive, destination, files=tuple(FILES), expected_hash=DIGEST)
        self.assertEqual({f.name: f.read_bytes() for f in destination.iterdir()},
                         {"config.json": b"existing checkpoint"})

    def test_namespaces_and_revisions_have_distinct_storage_paths(self):
        with patch.object(storage, "PROJECT_ROOT", self.root), patch.dict(os.environ, {"NEURON_RIPPER_HOME": ""}):
            for owner in ("first-org", "second-org"):
                identifier = f"{owner}/tiny"
                installed = storage.weights_dir(identifier, "revision-1")
                self.assertEqual(installed, self.root / "weights" / owner / "tiny" / "revision-1")
                self.assertNotEqual(installed, storage.weights_dir(identifier, "revision-2"))
                installed.mkdir(parents=True)
                for model in (identifier, installed):
                    run = storage.default_run_dir(model, "phase-timing")
                    self.assertEqual(run.parent, self.root / "runs" / owner / "tiny" / "phase-timing")
                    self.assertRegex(run.name, r"^\d{8}-\d{6}-\d{6}$")
                    self.assertFalse(run.exists())

    def test_external_data_home_moves_weights_and_runs(self):
        home = self.root / "data"
        with patch.dict(os.environ, {"NEURON_RIPPER_HOME": str(home)}):
            target = storage.weights_dir("org/tiny", "version")
            self.assertEqual(target, home / "weights/org/tiny/version")
            install_snapshot(self.archive, target, files=tuple(FILES), expected_hash=DIGEST)
            self.assertEqual(local_checkpoint_sha256(target), DIGEST)
            for source in ("org/tiny", target):
                self.assertEqual(storage.default_run_dir(source, "demo").parent, home / "runs/org/tiny/demo")

    def test_import_weights_help_runs_without_third_party_packages(self):
        result = subprocess.run(
            [sys.executable, "-S", "-B", "-m", "neuron_ripper", "import-weights", "--help"],
            cwd=storage.PROJECT_ROOT, env={**os.environ, "PYTHONPATH": ""},
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("source", result.stdout)


if __name__ == "__main__":
    unittest.main()
