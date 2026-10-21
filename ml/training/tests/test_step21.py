"""Meridian isolation, calibration, optional search, and inference checks."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile
from io import BytesIO

import numpy as np
from PIL import Image
import torch

from ml.inference import compass, engine, meridian as md
from scripts import fit_meridian, local_bank, portable, step21


class MeridianTests(unittest.TestCase):
    @unittest.skipUnless(engine.has_reference_models(), "requires the fitted reference banks")
    def test_model(self):
        config, (bank, projections, cues), nets = md.settings()
        self.assertEqual(engine.DEFAULT_MODE, "compass")
        self.assertEqual(len(nets), len(fit_meridian.TRIALS))
        self.assertEqual(len(bank[0]), 8604)
        self.assertFalse(bank[5].any())
        self.assertEqual(len(projections), 5)
        self.assertTrue(cues[0].isfinite().all())
        torch.testing.assert_close(bank[0], compass.settings()[1][0])
        self.assertEqual(config["epoch"], 2)
        for path in (md.TABLE, md.BANK, Path(md.__file__)):
            self.assertIn("ml/inference/" + path.name, portable.APP)
        with np.load(md.BANK, allow_pickle=False) as z:
            self.assertFalse(
                {"photo_id", "id", "creator_id", "filename", "sequence"} & set(z.files)
            )

    def test_shapes(self):
        for x in (
            torch.empty(0, 4, 1024),
            torch.empty(4, 1024),
            torch.full((1, 4, 1024), torch.inf),
        ):
            with self.assertRaises(ValueError):
                md.rank(None, x, None, None)
        with self.assertRaises(ValueError):
            md.extra_pixels(Image.new("RGB", (128, 128)), "unknown")

    def test_voter_checkpoint_cycle(self):
        for cycle in (0, 16):
            with self.assertRaisesRegex(ValueError, "cycle"):
                fit_meridian.refit([], (), None, None, cycle=cycle)

    def test_reference_split(self):
        valid = torch.ones(8614, dtype=torch.bool)
        valid[0:8] = False
        valid[5500:5502] = False
        folds = fit_meridian.plan(valid)
        held, fit = folds[-1]
        self.assertEqual((len(held), len(fit)), (1280, 7326))
        self.assertFalse(torch.isin(fit, held).any())
        self.assertTrue(torch.cat([q for q, _ in folds[:-1]]).sort().values.equal(fit))
        for queries, refs in folds:
            self.assertFalse(torch.isin(queries, refs).any())
            self.assertFalse(torch.isin(held, refs).any())

    def test_distinct_sequences(self):
        s = torch.tensor([[0.95, 0.70, 0.9, 0.85, 0.2], [0.4, 0.6, 0.9, 0.85, 0.7]])
        score, ids = local_bank.top_distinct(s, torch.tensor([0, 1, 0, 1, 0]))
        self.assertEqual(ids[:, :2].tolist(), [[0, 3], [2, 3]])
        self.assertFalse(score[:, 2:].isfinite().any())

    @torch.inference_mode()
    def test_local_bank(self):
        gen = torch.Generator().manual_seed(36)

        class Simple:
            classif = torch.nn.Sequential(
                torch.nn.Identity(), torch.nn.Identity(), torch.nn.Identity()
            )

        vectors = torch.randn(120, 32, generator=gen)
        x = torch.randn(2, 4, 32, generator=gen)
        pts = torch.tensor(
            [[[1.0, 179.8], [1.0, -179.8]], [[45.0, -100.0], [30.0, -90.0]]], dtype=torch.float64
        )
        original = pts[:, 0], pts, None, torch.tensor([[0.7, 0.3], [0.8, 0.2]])
        coords = torch.tensor([[1.0, 179.9]], dtype=torch.float64).repeat(len(vectors), 1)
        for sequences in (torch.zeros(len(vectors), dtype=torch.long), torch.arange(len(vectors))):
            bank = local_bank.build(Simple(), vectors.clone(), coords, sequences)
            pred = local_bank.rerank(Simple(), x, original, bank)
            self.assertTrue(pred.isfinite().all())
            self.assertTrue(abs(pred[0, 1]) > 179)
            torch.testing.assert_close(pred[1], original[0][1])
            if not sequences.any():
                torch.testing.assert_close(pred, original[0])

    def test_cache_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            buf = BytesIO()
            Image.new("RGB", (128, 80)).save(buf, format="JPEG")
            with ZipFile(root / "tiny.zip", "w") as z:
                z.writestr("a.jpg", buf.getvalue())
            args = (None, root / "tiny.zip", [(1, "a.jpg")], root / "extra", ["scene"])
            with patch.object(md, "encode", return_value=torch.ones(1, 1, 1024)) as fn:
                for _ in range(2):
                    self.assertEqual(step21.cached_extras(*args).shape, (1, 1, 1024))
                self.assertEqual(fn.call_count, 1)
                (file,) = (root / "extra").glob("*.npy")
                np.save(file, np.full((1, 1, 1024), np.nan, dtype=np.float32))
                with self.assertRaises(ValueError):
                    step21.cached_extras(*args)

    @unittest.skipUnless(engine.has_reference_models(), "requires the fitted reference banks")
    def test_summary(self):
        rows = [(i, "a", 0, 0, 0, "", str(i)) for i in range(8)]
        p = np.array([[0.0, 60.0]] * 8)
        pins = {
            k: p
            for k in (
                "balanced",
                "combined",
                "adaptive",
                "regional",
                "ensemble",
                "atlas",
                "compass",
            )
        }
        pins.update(meridian=p * 0, deep=p, local=p * 0)
        report, _ = step21.summarize(rows, pins, {"meridian": np.full(8, 0.9)})
        self.assertEqual(report["comparisons"]["meridian_vs_compass"]["gained_25km"], 8)
        self.assertEqual(report["comparisons"]["deep_vs_meridian"]["over_2500km_change"], 8)
        self.assertEqual(report["comparisons"]["local_vs_meridian"]["geoscore_delta"], 0)
        self.assertAlmostEqual(report["coverage_200"]["meridian"]["brier"], 0.01)
