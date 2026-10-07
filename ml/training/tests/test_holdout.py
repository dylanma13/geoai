"""Offline checks for split separation, paired scoring, and checkpoint matching."""

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from ml.training.holdout import select_rows
from scripts import evaluate as ev


class EvaluationTests(unittest.TestCase):
    def test_overlap_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta = Path(tmp) / "test.csv"
            path = Path(tmp) / "test.zip"
            with meta.open("w", newline="") as f, zipfile.ZipFile(path, "w") as z:
                writer = csv.writer(f)
                writer.writerow(
                    ("id", "latitude", "longitude", "country", "sequence", "quadtree_10_1000")
                )
                for i, content in enumerate([b"id", b"seq", b"dup", b"same", b"same", b"ok"], 1):
                    writer.writerow((i, 0, 0, "US", str(i), 1))
                    z.writestr(f"04/{i}.jpg", content)
            training = ({1}, {"2"}, {hashlib.blake2b(b"dup", digest_size=16).digest()})
            rows, rejected = select_rows(meta, path, training)
            self.assertEqual([r[0] for r in rows], [4, 6])
            self.assertEqual(rejected, dict(same_id=1, same_sequence=1, duplicate_bytes=2))

    def test_sequence_pairing_and_thresholds(self):
        # Every complete sequence has the same mean change of zero.
        a, b = np.array([25.0, 80.0, 5.0]), np.array([80.0, 25.0, 5.0])
        result = ev.paired(a, b, ["drive1", "drive1", "drive2"])
        self.assertEqual(result["sequences"], 2)
        self.assertEqual(result["bootstrap_95_pct"], [0.0, 0.0])
        self.assertEqual(result["gained_25km"], 1)
        self.assertEqual(result["lost_25km"], 1)
        self.assertAlmostEqual(ev.metrics(a)["within_25km_pct"], 200 / 3)
        self.assertEqual(ev.metrics(np.zeros(2))["geoscore"], 5000.0)
        with self.assertRaises(ValueError):
            ev.paired(a, b[:1], ["drive1", "drive2"])

    def test_sign(self):
        a = np.array([30.0, 500.0, 800.0])
        result = ev.paired(a, a * 0.5, ["a", "b", "c"])
        self.assertGreater(result["bootstrap_95_pct"][0], 0)
        self.assertLess(result["median_delta_km"], 0)

    def test_checkpoint_validation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ev, "RUNS", Path(tmp)):
            profile = {"label": "FP32", "batch": 1}
            run = ev.cache_key(profile)
            folder = Path(tmp) / "acceleration" / run / "archive"
            folder.mkdir(parents=True)
            cfg = dict(data="a", preset="archive", epochs=3, acceleration=profile)
            report = dict(config=cfg, best_epoch=3, epochs=[{}, {}, {}], best_source="candidate")
            (folder / "report.json").write_text(json.dumps(report))
            torch.save(dict(config=cfg, epoch=3), folder / "best.pt")
            self.assertEqual(ev.checkpoint(run, "a")[0]["epoch"], 3)
            with self.assertRaises(ValueError):
                ev.checkpoint(run, "wrong")
            torch.save(dict(config=cfg, epoch=2), folder / "best.pt")
            with self.assertRaises(ValueError):
                ev.checkpoint(run, "a")
            with self.assertRaises(ValueError):
                ev.checkpoint("../archive", "a")
