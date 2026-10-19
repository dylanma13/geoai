"""Integration guards for the Atlas model."""

import unittest

import numpy as np
import torch

from ml.inference import atlas, engine
from scripts import step19, portable


class AtlasTests(unittest.TestCase):
    @unittest.skipUnless(engine.has_reference_models(), "requires the fitted reference banks")
    def test_installed(self):
        self.assertEqual(engine.DEFAULT_MODE, "compass")
        cfg, bank, nets = atlas.settings()
        self.assertEqual(len(nets), 2)
        self.assertEqual(len(bank[0]), 6647)
        self.assertEqual(cfg["epoch"], 2)
        self.assertTrue((bank[0].abs() <= torch.tensor([90.0, 180.0])).all())
        for path in (atlas.BANK, atlas.TABLE):
            self.assertIn("ml/inference/" + path.name, portable.APP)
        with np.load(atlas.BANK, allow_pickle=False) as saved:
            self.assertEqual(
                set(saved.files),
                {"points", "group"} | {f"{k}{j}" for j in range(7) for k in ("center", "ref")},
            )

    def test_guard(self):
        for x in (
            torch.zeros(1, 3, 1024),
            torch.zeros(0, 4, 1024),
            torch.full((1, 4, 1024), float("nan")),
        ):
            with self.assertRaises(ValueError):
                atlas.rank(None, x, None, None)

    @unittest.skipUnless(engine.has_reference_models(), "requires the fitted reference banks")
    def test_independence(self):
        torch.manual_seed(97)
        cfg, bank, nets = atlas.settings()
        xyz, group, ref = bank
        small = xyz[:96], group[:96], [(mu, matrix[:, :96]) for mu, matrix in ref]
        desc = tuple(torch.randn(3, len(mu)) for mu, _ in ref)
        points = torch.rand(3, 96, 2).double() * 100 - 50
        mass = torch.randn(3, 96).softmax(1)
        reg = points[:, 0], points, mass, mass
        ad = points[:, 1]
        block = atlas.prepare(reg, ad, desc, small)
        out = atlas.distribution(reg, block, nets, cfg["bonus"])
        self.assertEqual(out[1].shape, (3, 80, 2))
        self.assertTrue(out[0].isfinite().all())
        torch.testing.assert_close(out[-1].sum(1), torch.ones(3))
        for i in range(3):
            g = tuple(v[i : i + 1] for v in reg)
            one = atlas.prepare(g, ad[i : i + 1], tuple(d[i : i + 1] for d in desc), small)
            pin = atlas.distribution(g, one, nets, cfg["bonus"])[0]
            torch.testing.assert_close(out[0][i : i + 1], pin, atol=0.0001, rtol=1e-6)
        mask = torch.zeros(3, 96, dtype=torch.bool)
        mask[:, :36] = True
        filtered = atlas.prepare(reg, ad, desc, small, mask)
        self.assertTrue((filtered[3] >= 36).all())

    def test_date_line(self):
        pts = torch.tensor([[[0.0, 179.8], [0.0, -179.8], [0.0, 0.0]]])
        mass = torch.tensor([[0.55, 0.4, 0.05]])
        pin = atlas.decide(pts, atlas.kernel(pts), mass)[0]
        self.assertGreater(abs(pin[0, 1]), 179.0)

    @unittest.skipUnless(engine.has_reference_models(), "requires the fitted reference banks")
    def test_metrics(self):
        rows = [(j, "", 0, 0, 1, "", str(j)) for j in range(4)]
        pos = np.array([[0.0, 45.0]] * 4)
        output = dict(
            balanced=pos, combined=pos, adaptive=pos, regional=pos, ensemble=pos, atlas=pos * 0
        )
        report, _ = step19.summarize(rows, output, dict(atlas=np.full(4, 0.9)))
        diff = report["comparisons"]["atlas_vs_ensemble"]
        self.assertEqual(diff["gained_25km"], 4)
        self.assertEqual(diff["over_2500km_change"], -4)
        self.assertTrue(report["target"]["atlas"]["above_4200"])
        self.assertFalse(report["target"]["ensemble"]["above_4200"])
        self.assertAlmostEqual(report["coverage_200"]["atlas"]["brier"], 0.01)
