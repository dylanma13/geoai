"""Offline tests using generated inputs and temporary caches."""

import hashlib
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch

from ml.inference import balanced, regional
from ml.training.finetune import Heads
from ml.training.refine import predictor
from ml.training.tests.test_finetune import toy
from scripts import fit_regional, step17


class RegionalTest(TestCase):
    def setUp(self):
        torch.manual_seed(1703)
        self.base = toy()
        self.tuned = predictor(self.base, Heads(self.base))
        self.x = torch.randn(7, 4, 4)
        self.b = balanced.rank(self.base, self.x)[0]
        self.table = torch.zeros(3), regional.calibration()[1]

    def test_calibration(self):
        prior, weights = regional.calibration()
        self.assertEqual(len(prior), 11399)
        self.assertTrue(prior.isfinite().all())
        self.assertGreater(len(weights), 25)
        data = regional.candidates(self.base, self.tuned, self.x)
        self.assertEqual(set(data[-1]), set(weights))

    def test_shapes_heat_and_batch(self):
        out = regional.rank(self.base, self.tuned, self.x, self.b, self.b, self.table, True)
        self.assertTrue(torch.equal(out["adaptive"], self.b))
        p, loc, utility, mass = out["regional"]
        self.assertTrue(torch.isfinite(utility).all())
        torch.testing.assert_close(mass.sum(1), torch.ones(len(p)))
        self.assertTrue((p.abs() <= torch.tensor([90, 180])).all())
        for i in range(len(p)):
            el = regional.rank(
                self.base,
                self.tuned,
                self.x[i : i + 1],
                self.b[i : i + 1],
                self.b[i : i + 1],
                self.table,
            )
            torch.testing.assert_close(el["regional"][0][0], p[i], atol=1e-4, rtol=1e-5)

    def test_boundaries(self):
        xy = torch.tensor([[[0.0, 179.9], [0.0, -179.9], [90.0, 180.0], [-90.0, -180.0]]])
        d = regional.distances(xy)
        self.assertAlmostEqual(d[0, 0, 1].item(), 22.24, delta=0.01)
        self.assertTrue(d.isfinite().all())
        torch.testing.assert_close(d, d.transpose(1, 2))
        torch.testing.assert_close(d.diagonal(dim1=1, dim2=2), torch.zeros(1, 4))

    def test_routes_to_both_models(self):
        pins = torch.tensor([[[40.0, 0.0], [40.0, 80.0]]] * 2)
        chosen, take = regional.choose_model(
            pins[:, 0], pins[:, 1], pins, torch.tensor([[0.8, 0.2], [0.1, 0.9]])
        )
        torch.testing.assert_close(chosen, pins[0])
        self.assertEqual(take.tolist(), [True, False])

    def test_invalid_views(self):
        for bad in (self.x[:0], self.x[:, :3], self.x * float("nan")):
            with self.assertRaises(ValueError):
                regional.candidates(self.base, self.tuned, bad)
        with self.assertRaises(ValueError):
            regional.candidates(self.base, None, self.x)

    def test_refinement_stays_local(self):
        inputs = regional.candidates(self.base, self.tuned, self.x)
        refined = regional.resolve(*inputs, self.table)[0]
        coarse = regional.resolve(*inputs, self.table, refine=False)[0]
        self.assertTrue((regional.haversine_km(refined, coarse) <= 400.01).all())

    def test_disjoint_sequences(self):
        rows = [(i, 0, 0.0, 0.0, 1, "", i // 2) for i in range(22000)]
        parts = fit_regional.partitions(rows)
        self.assertEqual(list(map(len, parts)), [1280, 4096, 768])
        seen = set()
        for part in parts:
            seq = set(r[6] for r in part)
            self.assertTrue(seen.isdisjoint(seq))
            seen.update(seq)
        self.assertEqual(parts, fit_regional.partitions(rows))

    def test_cached_order_fingerprint_and_incomplete(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "views.sqlite3"
            db = sqlite3.connect(path)
            db.execute("CREATE TABLE views(id INTEGER PRIMARY KEY,vec BLOB,checksum BLOB)")
            for i in (2, 4):
                v = np.full((4, 1024), i, dtype="<f4").tobytes()
                db.execute(
                    "INSERT INTO views VALUES (?,?,?)",
                    (i, v, hashlib.sha256(f"key/{i}/".encode() + v).digest()),
                )
            db.commit()
            db.close()
            snapshot = path.read_bytes()
            rows = [(4,), (2,)]
            data = step17.cached_views(path, rows, "key")
            self.assertEqual(data[:, 0, 0].tolist(), [4.0, 2.0])
            for items, key in ((rows, "wrong"), (rows + [(3,)], "key"), (rows * 2, "key")):
                with self.assertRaises(ValueError):
                    step17.cached_views(path, items, key)
            self.assertEqual(path.read_bytes(), snapshot)

    def test_metric_signs_and_previous_score(self):
        rows = [(i, "photo", 0.0, 0.0, 0, "", i) for i in range(12)]
        pins = {
            n: np.array([[0.0, 110.0]] * len(rows)) for n in ("balanced", "combined", "adaptive")
        }
        pins["regional"] = np.zeros((len(rows), 2))
        report, _ = step17.summarize(rows, pins)
        diff = report["comparisons"]["regional_vs_combined"]
        self.assertGreater(diff["geoscore_delta"], 0)
        self.assertEqual(diff["gained_25km"], 12)
        self.assertEqual(diff["over_2500km_change"], -12)
        report["metrics"]["combined"]["geoscore"] += 2
        with self.assertRaises(ValueError):
            step17.summarize(rows, pins, report)
