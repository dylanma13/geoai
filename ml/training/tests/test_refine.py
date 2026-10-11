"""Offline guardrails for the five-archive tuning experiment."""

import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from ml.training import refine
from ml.training.features import Split
from ml.training.tests.test_finetune import toy
from ml.training.finetune import Heads
from scripts import refine as cli
from scripts.train import atomic_save
from scripts.evaluate import metrics


class RefineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(10)
        self.base = toy()
        self.x = torch.randn(11, 4)
        self.ids = torch.arange(11) % 3
        self.gps = torch.tensor([[3.0, 2.0], [2.0, 88.0], [2.0, -87.0]] * 4, dtype=torch.float64)[
            :11
        ]
        self.data = Split(self.x, self.ids, self.gps)

    def test_partial_regression_matches_output_and_gradients(self):
        heads = Heads(self.base)
        offsets = refine.offsets(heads.reg, self.x, self.ids)
        exact = heads.reg(self.x).view(11, -1, 2)[torch.arange(11), self.ids]
        torch.testing.assert_close(offsets, exact)
        for part in (heads.reg[4], heads.reg[5]):
            a = torch.autograd.grad(offsets.sum(), part.weight, retain_graph=True)[0]
            b = torch.autograd.grad(exact.sum(), part.weight, retain_graph=True)[0]
            torch.testing.assert_close(a, b)

    def test_smoke_is_disposable(self):
        original = Heads(self.base).snapshot()
        loss = refine.smoke(self.base, self.data)
        self.assertGreater(loss, 0.0)
        for k, v in Heads(self.base).snapshot().items():
            self.assertTrue(torch.equal(v, original[k]))

    def test_guard_against_leakage(self):
        row = (1, "photo", 0.0, 0.0, "drive", b"duplicate", "US", 10)
        for args in [
            ({1}, set(), set()),
            (set(), {"drive"}, set()),
            (set(), set(), {b"duplicate"}),
        ]:
            with self.assertRaisesRegex(ValueError, "leakage"):
                cli.check_rows([row], *args)

    def test_step9_mismatch(self):
        report = {"source": "x", "records": [{"id": "1", "predictions": {"fusion": [1, 2]}}]}
        cli.verify_step9(report, [(1,)], {"source": "x"}, torch.tensor([[1.0, 2.0]]))
        with self.assertRaises(ValueError):
            cli.verify_step9(report, [(2,)], {"source": "x"}, torch.tensor([[1.0, 2.0]]))
        with self.assertRaises(ValueError):
            cli.verify_step9(report, [(1,)], {"source": "x"}, torch.tensor([[1.0, 3.0]]))

    def test_resumes_exactly_and_refuses_mismatched_data(self):
        cfg = dict(recipe=dict(refine.RECIPE, epochs=2, batch=3, save_every=2), data="one")
        with TemporaryDirectory() as t, redirect_stdout(io.StringIO()):
            a, b = Path(t) / "a", Path(t) / "b"
            a.mkdir()
            b.mkdir()

            def train(path):
                return refine.fit(self.base, self.data, self.data, cfg, path, metrics, atomic_save)

            original, stats = train(a)
            real = refine.update
            calls = []

            def abort(*args):
                calls.append(1)
                if len(calls) == 4:
                    raise KeyboardInterrupt()
                return real(*args)

            with (
                patch.object(refine, "update", side_effect=abort),
                self.assertRaises(KeyboardInterrupt),
            ):
                train(b)
            self.assertEqual(torch.load(b / "resume.pt", weights_only=True)["step"], 2)
            resumed, stats2 = train(b)
            self.assertEqual(stats, stats2)
            for file in ["candidate.pt", "resume.pt"]:
                pair = [torch.load(folder / file, weights_only=True) for folder in (a, b)]
                key = "head" if file == "resume.pt" else "weights"
                for name, v in pair[0][key].items():
                    self.assertTrue(torch.equal(v, pair[1][key][name]))
            self.assertTrue(
                torch.equal(refine.predict(original, self.x), refine.predict(resumed, self.x))
            )
            cfg["data"] = "new"
            with self.assertRaisesRegex(ValueError, "settings changed"):
                train(b)

    def test_only_validation_selects_epoch(self):
        cfg = dict(recipe=dict(refine.RECIPE, epochs=3, batch=4))
        fake = iter([3000.0, 3050.0, 3010.0, 3020.0])
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            _, history = refine.fit(
                self.base,
                self.data,
                self.data,
                cfg,
                Path(tmp),
                lambda distances: {"geoscore": next(fake), "median_km": 1.0},
                atomic_save,
            )
            self.assertEqual(history["chosen"], 1)
            self.assertEqual(torch.load(Path(tmp) / "candidate.pt", weights_only=True)["epoch"], 1)
