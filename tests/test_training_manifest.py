"""The run manifest must pin every source artifact before training."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trainer"))
from data.manifest import artifact_paths, verify_manifest, write_manifest


class TrainingManifestTest(unittest.TestCase):
    def test_hashes_and_missing_manifest_reject_changed_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir, model_dir = root / "data", root / "model"
            tokenizer = root / "tokenizer.json"
            data_dir.mkdir()
            model_dir.mkdir()
            paths = artifact_paths(data_dir, model_dir, tokenizer)
            for key, path in paths.items():
                path.write_bytes(key.encode())
            with self.assertRaisesRegex(FileNotFoundError, "missing training manifest"):
                verify_manifest(data_dir, model_dir, tokenizer)
            manifest_path = write_manifest(data_dir, model_dir, tokenizer)
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(set(manifest["files"]), set(paths))
            self.assertEqual(len(manifest["commit"]), 40)
            verify_manifest(data_dir, model_dir, tokenizer)
            for key, path in paths.items():
                original = path.read_bytes()
                path.write_bytes(original + b"changed")
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    verify_manifest(data_dir, model_dir, tokenizer)
                path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
