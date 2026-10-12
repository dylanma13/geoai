import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import import_models


class ModelImportTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.files = {"bank": b"features", "weights": b"head"}
        for name, data in self.files.items():
            (self.source / name).write_bytes(data)
        spec = {name: hashlib.sha256(data).hexdigest() for name, data in self.files.items()}
        self.enterContext(patch.object(import_models, "FILES", spec))

    def test_only_listed_files_are_copied(self):
        (self.source / "private.jpg").touch()
        self.assertEqual(import_models.install(self.source, self.root), 2)
        self.assertFalse((self.root / "private.jpg").exists())
        self.assertEqual(import_models.install(self.source, self.root), 0)

    def test_invalid_checkpoint_leaves_no_partial_copy(self):
        (self.source / "weights").write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            import_models.install(self.source, self.root)
        self.assertEqual(list(self.root.iterdir()), [self.source])

    def test_preserve_local_changes(self):
        original = self.root / "bank"
        original.write_bytes(b"custom")
        with self.assertRaises(ValueError):
            import_models.install(self.source, self.root)
        self.assertEqual(original.read_bytes(), b"custom")
