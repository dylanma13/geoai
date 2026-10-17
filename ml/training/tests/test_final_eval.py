from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import io
from contextlib import redirect_stdout

import numpy as np
from PIL import Image
import torch

from ml.training.tests.test_finetune import toy
from ml.training import refine
from ml import final_report
from scripts import final_eval as f


def rows():
    return [(i, str(i) + ".jpg", 0.0, i + 1.0, 5, "US", "seq" + str(i)) for i in range(6)]


class FinalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_sequence_selection(self):
        data = rows() + [(55, "other.jpg", 25.0, 12.0, 5, "GB", "seq0")]
        chosen, n = f.draw(data, 5)
        self.assertEqual(n, 6)
        self.assertEqual(chosen, f.draw(data[::-1], 5)[0])
        self.assertEqual(len({r[6] for r in chosen}), 5)
        with self.assertRaises(ValueError):
            f.draw(data, 7)

    def test_single_and_fused(self):
        torch.manual_seed(15)
        model = toy()
        for head in (model.classif, model.reg):
            head[0] = torch.nn.Sequential(torch.nn.Linear(1024, 4), head[0])
        x = torch.randn(4, 1024)
        model.encode = lambda views: x
        with Image.new("RGB", (100, 50)) as im:
            pred = f.predict(model, model, model, im)
        fused = x[:1] * 0.5 + x[1:].mean(0, keepdim=True) * 0.5
        np.testing.assert_allclose(pred[1], refine.predict(model, fused)[0].numpy())
        np.testing.assert_allclose(pred[2], pred[1])
        np.testing.assert_allclose(pred[0], f.hypotheses(model, x[:1])[0][0, 0].numpy())

    def test_earlier_duplicates(self):
        with self.assertRaises(ValueError):
            f.summarize(rows() + [rows()[0]], np.zeros((7, 3, 2)))
        for a in [np.full((3, 2), np.nan), np.full((3, 2), 181.0), np.zeros((2, 2))]:
            with self.assertRaises(ValueError):
                f.valid(a)

    def test_resume_and_corruption(self):
        data = rows()
        path = self.root / "photos.zip"
        b = io.BytesIO()
        Image.new("RGB", (64, 64)).save(b, "JPEG")
        with zipfile.ZipFile(path, "w") as z:
            for r in data:
                z.writestr(r[1], b.getvalue())

        def scan():
            return f.scan(self.root, data, path, None, None, None, dict(test=1))

        with patch.object(f, "predict", return_value=np.ones((3, 2))) as run:
            first = scan()
            np.testing.assert_equal(first, scan())
            self.assertEqual(run.call_count, len(data))
        with sqlite3.connect(self.root / "progress.sqlite3") as db:
            db.execute("UPDATE predictions SET points=X'0001' WHERE id=2")
        db.close()
        with self.assertRaises(ValueError):
            scan()

    def test_scores(self):
        points = np.array([[[0.0, 0.0], [0.0, 0.0], [0.0, r[3]]] for r in rows()])
        metrics, tests, errors = f.summarize(rows(), points)
        self.assertEqual(metrics["tuned"]["geoscore"], 5000.0)
        self.assertEqual(metrics["tuned"]["within_25km_pct"], 100.0)
        self.assertGreater(tests["tuning"]["bootstrap_95_pct"][0], 0)
        self.assertIn("favors the tuned", final_report.interpretation(tests["tuning"]))
        self.assertIn("includes zero", final_report.interpretation(tests["views"]))
        self.assertIn("original", final_report.interpretation(dict(bootstrap_95_pct=[-4, -1])))

    def test_wrong_download_stays_unpublished(self):
        def fake(url, path, size):
            path.write_bytes(b"bad")

        with (
            patch.object(f.catalog, "RAW", self.root),
            patch.object(f.download, "transfer", fake),
            patch.object(f, "SIZE", 3),
            self.assertRaises(ValueError),
        ):
            f.archive()
        self.assertFalse((self.root / f.ARCHIVE).exists())
