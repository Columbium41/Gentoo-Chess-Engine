import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training.artifacts import publish_artifacts, validate_artifact_paths


class ArtifactPublicationTest(unittest.TestCase):
    def test_rejects_symlink_alias_of_input_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.bin"
            source.write_bytes(b"source")
            alias = root / "alias.bin"
            alias.symlink_to(source)
            with self.assertRaisesRegex(ValueError, "collid"):
                validate_artifact_paths([source], [alias])
            self.assertEqual(source.read_bytes(), b"source")

    def test_rolls_back_complete_set_when_late_publish_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old_data, old_manifest = root / "data", root / "manifest"
            old_data.write_bytes(b"old data")
            old_manifest.write_bytes(b"old manifest")
            staged_data, staged_manifest = root / "new-data", root / "new-manifest"
            staged_data.write_bytes(b"new data")
            staged_manifest.write_bytes(b"new manifest")
            destinations = [(staged_data, old_data), (staged_manifest, old_manifest)]
            import training.artifacts as artifacts
            real_replace = artifacts.os.replace
            failed = False

            def fail_manifest_install(source, destination):
                nonlocal failed
                if Path(source) == staged_manifest and not failed:
                    failed = True
                    raise OSError("injected")
                return real_replace(source, destination)

            with patch.object(artifacts.os, "replace", side_effect=fail_manifest_install):
                with self.assertRaisesRegex(OSError, "injected"):
                    publish_artifacts(destinations, manifest_last=old_manifest)
            self.assertEqual(old_data.read_bytes(), b"old data")
            self.assertEqual(old_manifest.read_bytes(), b"old manifest")

    def test_preserves_backup_when_restore_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old_data, old_manifest = root / "data", root / "manifest"
            staged_data, staged_manifest = root / "new-data", root / "new-manifest"
            old_data.write_bytes(b"prior data")
            old_manifest.write_bytes(b"prior manifest")
            staged_data.write_bytes(b"new data")
            staged_manifest.write_bytes(b"new manifest")
            import training.artifacts as artifacts
            real_replace = artifacts.os.replace

            def fail_install_and_restore(source, destination):
                source, destination = Path(source), Path(destination)
                if source == staged_manifest:
                    raise OSError("late install failure")
                if source.suffix == ".bak" and destination == old_data:
                    raise OSError("restore failure")
                return real_replace(source, destination)

            with patch.object(artifacts.os, "replace", side_effect=fail_install_and_restore):
                with self.assertRaisesRegex(OSError, "late install failure") as raised:
                    publish_artifacts(
                        [(staged_data, old_data), (staged_manifest, old_manifest)],
                        manifest_last=old_manifest,
                    )

            backups = list(root.glob(".data.*.bak"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_bytes(), b"prior data")
            self.assertEqual(old_manifest.read_bytes(), b"prior manifest")
            self.assertTrue(any(str(backups[0]) in note for note in getattr(raised.exception, "__notes__", [])))


if __name__ == "__main__":
    unittest.main()
