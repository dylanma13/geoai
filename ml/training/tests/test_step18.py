"""Independent checks for the local pin, calibration, packaging and detail cache."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from ml.inference import detail, engine, precision
from scripts import step18, fit_precision


class PrecisionTests(unittest.TestCase):
    @unittest.skipUnless(engine.has_reference_models(), "requires the fitted reference banks")
    def test_default_and_bank(self):
        self.assertEqual(engine.DEFAULT_MODE, "compass")
        cfg, bank = precision.settings()
        self.assertEqual(bank[0].shape, (5369, 2))
        self.assertEqual(len(bank[1]), 2)
        self.assertEqual(set(cfg["coverage"]), {"regional", "refined", "ensemble"})
        with np.load(precision.BANK, allow_pickle=False) as z:
            self.assertEqual(
                set(z.files), {"coordinates", "head", "head_mean", "visual", "visual_mean"}
            )

    def test_dateline_tight_and_far(self):
        anchor = torch.tensor([[0.0, 179.8], [45.0, -90.0], [31.0, 0.0]], dtype=torch.float64)
        p = torch.stack([anchor, torch.tensor([[0.0, -179.4], [45.0, -89.0], [31.0, 170.0]])], 1)
        weight = torch.tensor([[0.1, 0.9], [0.95, 0.05], [0.2, 0.8]])
        got = precision.nearby(anchor, p, weight)
        self.assertGreater(got[0, 1], 179.8)
        self.assertTrue((precision.km(anchor[:, None], got[:, None]) < 24).all())
        torch.testing.assert_close(got[1:], anchor[1:])

    def test_limit(self):
        q = torch.tensor([[0.0, 0.0]])
        p = torch.tensor([[[0.0, 0.0], [0.0, 3.5]]])
        result = precision.nearby(q, p, torch.tensor([[0.005, 0.995]]))
        self.assertLess(precision.km(q[:, None], result[:, None]).item(), 24)

    def test_camera_split(self):
        rows = [[None] * 6 + [k] for k in ("one", "one", "demo", "two", "other")]
        idx = fit_precision.indices(rows, [True, True, True, True, False], {"demo"})
        self.assertEqual(idx.tolist(), [0, 3])

    @unittest.skipUnless(engine.has_reference_models(), "requires the fitted reference banks")
    def test_reference_independence(self):
        torch.manual_seed(20)
        bank = precision.settings()[1]
        d = (torch.randn(3, 512), torch.randn(3, 1024))
        p = torch.rand(3, 12, 2) * 90
        reg = (p[:, 0], p, torch.rand(3, 12), torch.rand(3, 12).softmax(1))
        f = precision.evidence(reg, p[:, 1], d, bank)
        z = precision.evidence(tuple(x[:1] for x in reg), p[:1, 1], tuple(x[:1] for x in d), bank)
        torch.testing.assert_close(f[:1], z, rtol=1e-4, atol=2e-5)
        offset = precision.correction(f, precision.settings()[0])
        self.assertEqual(offset.shape, (3, 12))
        self.assertTrue(offset.isfinite().all())

    def test_probabilities(self):
        out = step18.reliability(
            np.array([0.0, 0.25, 0.75, 1.0]), np.array([301, 250, 200, 0]), 0.5
        )
        self.assertAlmostEqual(out["brier"], 0.03125)
        self.assertEqual(out["constant"], 0.25)
        self.assertEqual(sum(t["count"] for t in out["bins"]), 4)
        for p in [np.nan, 1.02, -0.01]:
            with self.assertRaises(ValueError):
                step18.reliability(np.array([p]), np.array([0]), 0.5)

    def test_detail_cache(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "test.zip"
            rows = []
            with ZipFile(archive, "w") as z:
                for i, size in enumerate([(128, 64), (60, 90), (70, 70)]):
                    buf = BytesIO()
                    Image.new("RGB", size).save(buf, "PNG")
                    name = str(i) + ".png"
                    z.writestr(name, buf.getvalue())
                    rows.append((i, name))

            def encode(_, pixels):
                self.assertEqual(sorted(pixels.shape[2:]), [252, 392])
                return torch.full((len(pixels), 1024), float(pixels.shape[2]))

            with patch.object(detail, "detail_encode", side_effect=encode) as mock:
                first = step18.fifth(None, archive, rows, root)
                self.assertEqual(first[:, 0].tolist(), [252, 392, 252])
                mock.reset_mock()
                torch.testing.assert_close(step18.fifth(None, archive, rows, root), first)
                mock.assert_not_called()
                next(root.glob("*/*.bin")).write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "Damaged"):
                    step18.fifth(None, archive, rows, root)
