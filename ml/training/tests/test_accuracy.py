"""Offline regression tests for Step 15. No data archives or downloads."""

import io
from pathlib import Path
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch
import zipfile

import numpy as np
from PIL import Image
import torch

from ml.inference import balanced, engine
from ml.training.tests.test_finetune import toy
from scripts import accuracy


class AccuracyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        torch.manual_seed(115)
        self.model = toy()
        self.x = torch.randn(11, 4, 4)

    def test_no_change_when_disabled(self):
        y = self.x[:, 0] * 0.5 + self.x[:, 1:].mean(1) * 0.5
        orig = engine.rank(self.model, y)
        rebuilt = balanced.rank(self.model, self.x, balanced.Recipe(1 / 6, 0.0, 0.0))
        for a, b in zip(orig, rebuilt):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)

    def test_finite_at_poles_and_small_spans(self):
        self.model.cell_center[0, 0] = 1
        self.model.cell_size_up.zero_()
        self.model.cell_size_down.zero_()
        self.model.classif[-1].weight.data.zero_()
        self.assertTrue(torch.isfinite(balanced.adjustment(self.model, balanced.DEFAULT)).all())
        pts, loc, score, mass = balanced.rank(self.model, self.x)
        self.assertTrue(torch.isfinite(pts).all())
        torch.testing.assert_close(mass.sum(1), torch.ones(len(pts)))

    def test_weights_unchanged_single_and_batch(self):
        old = {k: v.clone() for k, v in self.model.classif.state_dict().items()}
        one = balanced.rank(self.model, self.x[:1])
        group = balanced.rank(self.model, self.x)
        for a, b in zip(one, group):
            torch.testing.assert_close(a, b[:1], atol=2e-5, rtol=1e-5)
        self.assertTrue(
            all(torch.equal(v, self.model.classif.state_dict()[k]) for k, v in old.items())
        )
        self.assertTrue((group[0].abs() <= torch.tensor([90, 180])).all())

    def test_reject_bad_input(self):
        for x in (self.x[:, 1:], self.x[:0], self.x * float("nan")):
            with self.assertRaises(ValueError):
                balanced.rank(self.model, x)
        with self.assertRaises(ValueError):
            balanced.Recipe(0.6)
        with self.assertRaises(ValueError):
            balanced.Recipe(area=float("nan"))

    def test_no_tuned_model_required(self):
        self.model.encode = Mock(return_value=self.x[0])
        with patch.object(engine, "models", return_value=(self.model, None, None)):
            result = engine.locate(Image.new("RGB", (72, 52)))
        self.model.encode.assert_called_once()
        self.assertNotIn("tuned", result)
        self.assertEqual(
            result["balanced"]["places"][0]["latitude"],
            round(float(accuracy.batch(self.model, self.x[:1])["balanced"][0, 0]), 6),
        )

    def test_audit_split(self):
        rows = [(i, "demo", 0, 0, 0, "US", "q" + str(i // 2)) for i in range(16000)]
        p, v, q = accuracy.separate(rows)
        self.assertEqual(len(v), 768)
        self.assertEqual(len(q), 4096)
        self.assertEqual(len({r[-1] for r in q}), len(q))
        self.assertFalse({r[-1] for r in q} & {r[-1] for r in p + v})
        flipped = [(*r[:2], 52.0, -7.0, *r[4:]) for r in rows]
        self.assertEqual(accuracy.id_hash(q), accuracy.id_hash(accuracy.separate(flipped)[2]))

    def test_threshold_and_stats(self):
        rows = [(i, "demo", 0.0, 179.99, 0, None, "s" + str(i)) for i in range(4)]
        old = np.array([[0, 179.99], [0, 179.99], [0, 0], [0, -179.99]])
        new = np.array([[0, -179.99], [0, 179.99], [0, 179.99], [0, 179.99]])
        result, errors = accuracy.report(rows, {"original": old, "balanced": new})
        self.assertLess(errors["balanced"][0], 3.0)
        stats = result["comparisons"]["balanced_vs_original"]
        self.assertEqual(stats["large_misses_avoided"], 1)
        self.assertEqual(stats["large_misses_added"], 0)
        self.assertEqual(stats["gained_25km"], 1)
        self.assertEqual(stats["over_2500km_change"], -1)
        with self.assertRaises(ValueError):
            accuracy.report(rows[:1] * 4, {"original": old, "balanced": new})

    def test_resume_checksum_and_device(self):
        rows = [(i, f"{i}.png", 0, 0, 0, "US", str(i)) for i in range(2)]
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        folder = Path(tmp)
        photo = io.BytesIO()
        Image.new("RGB", (64, 80)).save(photo, format="PNG")
        with zipfile.ZipFile(folder / "a.zip", "w") as archive:
            for row in rows:
                archive.writestr(row[1], photo.getvalue())

        class Encoder:
            count = 0

            def encode(self, views):
                self.count += 1
                return torch.ones(4, 1024)

        encoder = Encoder()

        def scan(key):
            return accuracy.scan(folder, folder / "a.zip", rows, None, None, encoder, key)

        pin = torch.tensor([[1.0, 3.0]])
        with patch.object(accuracy, "batch", return_value={"original": pin, "balanced": pin}):
            scan("one")
            self.assertEqual(encoder.count, 2)
            self.assertEqual(scan("one")["balanced"].shape, (2, 2))
            self.assertEqual(encoder.count, 2)
            with self.assertRaises(ValueError):
                scan("two")
            with sqlite3.connect(folder / "progress.sqlite3") as db:
                db.execute("UPDATE outputs SET raw = ? WHERE id = 1", (b"bad",))
            db.close()
            with self.assertRaises(ValueError):
                scan("one")
