"""Step 16. Offline checks using small, controlled heads and generated image data."""

import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from PIL import Image
import torch

from ml.inference import balanced, engine
from ml.training.finetune import Heads
from ml.training.refine import predictor
from ml.training.tests.test_finetune import toy
from scripts import combine


class CombineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(48)
        self.base = toy()
        self.heads = Heads(self.base).eval()
        self.tuned = predictor(self.base, self.heads)
        self.views = torch.randn(4, 4)

    def test_identity(self):
        points = combine.predict(self.base, self.tuned, self.views[None])
        torch.testing.assert_close(points["combined"], points["balanced"])
        torch.testing.assert_close(points["tuned"], points["original"])

    def test_changed_regression_and_single_pass(self):
        with torch.no_grad():
            self.heads.reg[4].weight[0].add_(1.3)
        self.base.encode = Mock(return_value=self.views)
        points = combine.predict(self.base, self.tuned, self.views[None])
        torch.testing.assert_close(
            points["combined"], balanced.rank(self.tuned, self.views[None])[0]
        )
        self.assertFalse(torch.allclose(points["combined"], points["balanced"]))
        with patch.object(engine, "models", return_value=(self.base, self.tuned, 2)):
            response = engine.locate(Image.new("RGB", (480, 300)))
        self.base.encode.assert_called_once()
        self.assertEqual(response["default"], "balanced")
        self.assertGreater(response["combined_shift_km"], 0)
        for k in combine.NAMES:
            place = response[k]["places"][0]
            actual = torch.tensor([place["latitude"], place["longitude"]])
            torch.testing.assert_close(actual, points[k][0].float(), atol=1e-5, rtol=0)

    def test_missing_export(self):
        self.base.encode = Mock(return_value=self.views)
        with patch.object(engine, "models", return_value=(self.base, None, None)):
            results = engine.locate(Image.new("RGB", (480, 300)))
        self.assertEqual(results["default"], "balanced")
        self.assertNotIn("combined", results)
        with self.assertRaises(ValueError):
            combine.predict(self.base, None, self.views[None])

    def test_paired_direction(self):
        rows = [(i, "a", 0.0, 0.0, None, None, i // 2) for i in range(4)]
        points = {k: [[0.0, 40.0]] * 4 for k in combine.NAMES}
        points["combined"] = [[0.0, 0.0]] * 4
        result, _ = combine.summarize(rows, points)
        self.assertEqual(result["sequences"], 2)
        delta = result["comparisons"]["combined_vs_balanced"]
        self.assertGreater(delta["bootstrap_95_pct"][0], 0)
        self.assertEqual(delta["gained_25km"], 4)
        self.assertEqual(delta["over_2500km_change"], -4)
        with self.assertRaises(ValueError):
            combine.summarize(rows + rows, points)

    def test_resume_and_checksum(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            archive = folder / "test.zip"
            buf = io.BytesIO()
            Image.new("RGB", (480, 300)).save(buf, "JPEG")
            with ZipFile(archive, "w") as z:
                z.writestr("photo.jpg", buf.getvalue())
            encoder = Mock()
            encoder.encode.return_value = torch.randn(4, 1024)
            args = (folder, archive, [(12, "photo.jpg")], encoder)
            first = combine.scan(*args, "one")
            second = combine.scan(*args, "one")
            torch.testing.assert_close(first, second)
            encoder.encode.assert_called_once()
            with self.assertRaises(ValueError):
                combine.scan(*args, "changed")
