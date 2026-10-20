"""Confirm the new prediction is optional and the reference gallery is frozen."""

import unittest

import numpy as np
import torch

from ml.inference import atlas, compass, engine
from scripts import portable, step20


class CompassTests(unittest.TestCase):
    @unittest.skipUnless(engine.has_reference_models(), "requires the fitted reference banks")
    def test_installation(self):
        self.assertEqual(engine.DEFAULT_MODE, "compass")
        config, bank, nets = compass.settings()
        self.assertEqual(config["epoch"], 2)
        self.assertEqual(len(nets), 6)
        self.assertEqual(len(bank[0]), 8604)
        self.assertEqual(int(bank[5].sum()), 1573)
        torch.testing.assert_close(bank[0][:6647], atlas.settings()[1][0])
        for p in (compass.BANK, compass.TABLE):
            self.assertIn("ml/inference/" + p.name, portable.APP)
        with np.load(compass.BANK, allow_pickle=False) as z:
            self.assertFalse(
                {"id", "photo_id", "creator_id", "sequence", "filename"} & set(z.files)
            )

    def test_inputs(self):
        for x in (
            torch.zeros(3, 1024),
            torch.zeros(0, 4, 1024),
            torch.full((1, 4, 1024), float("nan")),
        ):
            with self.assertRaises(ValueError):
                compass.rank(None, x, None, None)

    @torch.inference_mode()
    @unittest.skipUnless(engine.has_reference_models(), "requires the fitted reference banks")
    def test_batch_independence(self):
        gen = torch.Generator().manual_seed(382)

        def rand(*shape):
            return torch.randn(*shape, generator=gen)

        cfg, bank, nets = compass.settings()
        d = tuple(rand(2, len(h[0])) for h in bank[2]) + (rand(2, 11399).log_softmax(1),)
        loc = (rand(2, 96, 2) * 30).clamp(-85, 85).double()
        mass = rand(2, 96).softmax(1)

        def predict(index):
            x = tuple(v[index] for v in d)
            g = loc[index, 0], loc[index], mass[index], mass[index]
            sims = compass.similarities(x, bank)
            block = compass.prepare(g, loc[index, 1], sims, bank)
            return compass.adjust(atlas.distribution(g, block, nets, cfg["bonus"]))

        output = predict(slice(None))
        torch.testing.assert_close(output[-1].sum(1), torch.ones(2))
        self.assertTrue(output[0].isfinite().all())
        for i in range(2):
            single = predict(slice(i, i + 1))
            torch.testing.assert_close(single[0], output[0][i : i + 1], atol=0.0002, rtol=1e-5)

    def test_date_line(self):
        pts = torch.tensor([[[2.0, 179.8], [2.0, -179.8], [0.0, 0.0]]])
        mass = torch.tensor([[0.5, 0.49, 0.01]])
        result = compass.adjust(atlas.decide(pts, atlas.kernel(pts), mass))
        self.assertGreater(abs(result[0][0, 1]), 179.0)

    @unittest.skipUnless(engine.has_reference_models(), "requires the fitted reference banks")
    def test_report(self):
        rows = [(j, "", 0, 0, 1, "", str(j)) for j in range(5)]
        pos = np.array([[0.0, 45.0]] * 5)
        output = dict(
            balanced=pos,
            combined=pos,
            adaptive=pos,
            regional=pos,
            ensemble=pos,
            atlas=pos,
            compass=pos * 0,
        )
        report, _ = step20.summarize(rows, output, dict(compass=np.full(5, 0.9)))
        diff = report["comparisons"]["compass_vs_atlas"]
        self.assertEqual(diff["gained_25km"], 5)
        self.assertEqual(diff["over_2500km_change"], -5)
        self.assertTrue(report["target"]["compass"]["above_4300"])
        self.assertFalse(report["target"]["atlas"]["above_4300"])
        self.assertAlmostEqual(report["coverage_200"]["compass"]["brier"], 0.01)
