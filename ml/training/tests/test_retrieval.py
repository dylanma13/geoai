"""Offline retrieval checks using tiny feature banks and synthetic metadata."""

import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from ml.retrieval import fit, search, affinity, combine, predict
from ml.training.features import CACHE_VERSION, fingerprint
from scripts import retrieve as r


class RetrievalTests(unittest.TestCase):
    def test_exact_cosine_and_no_repeat_votes(self):
        x = torch.tensor([[1.0, 0.0], [0.9, 0.05], [-1.0, 0.0], [0.0, -1.0]])
        center, bank = fit(x)
        m = search(bank, center, torch.tensor([1, 1, 2, 3]), x[:1])
        self.assertEqual(int(m.index[0, 0]), 0)
        self.assertAlmostEqual(float(m.similarity[0, 0]), 1.0, places=5)
        valid = m.index[0][torch.isfinite(m.similarity[0])]
        self.assertEqual(set(valid.tolist()), {0, 2, 3})
        self.assertAlmostEqual(float(m.weights.sum()), 1.0, places=5)
        self.assertEqual(float(m.weights[0, -1]), 0.0)

    def test_date_line_and_near_tie(self):
        points = torch.tensor([[[0.0, 0.0], [0.0, 179.9]]])
        match = torch.tensor([[[0.0, -179.9]]])
        sim = affinity(points, match)
        self.assertGreater(float(sim[0, 1, 0]), 0.98)
        result = combine(points, torch.tensor([[0.51, 0.49]]), match, torch.ones(1, 1))
        torch.testing.assert_close(result["baseline"], points[:, 0])
        torch.testing.assert_close(result["consensus"], points[:, 0])
        torch.testing.assert_close(result["hybrid"], points[:, 1])
        torch.testing.assert_close(result["nearest"], match[:, 0])

    def test_strong_model_prediction_survives_distant_neighbor(self):
        points = torch.tensor([[[15.0, 0.0], [0.0, 130.0]]])
        res = combine(points, torch.tensor([[0.99, 0.01]]), points[:, 1:], torch.ones(1, 1))
        torch.testing.assert_close(res["baseline"], res["hybrid"])

    def test_input_checks_and_tied_logits(self):
        with self.assertRaises(ValueError):
            fit(torch.ones(4, 2))
        x = torch.eye(4)
        mean, bank = fit(x)
        index = dict(center=mean, matrix=bank, sequences=torch.arange(4), gps=torch.zeros(4, 2))
        base = SimpleNamespace(
            classif=lambda x: torch.zeros(len(x), 40),
            reg=lambda x: torch.zeros(len(x), 80),
            cell_size_up=torch.ones(40, 2),
            cell_size_down=torch.ones(40, 2),
            cell_center=torch.arange(80).reshape(40, 2) / 100,
        )
        pred, _ = predict(base, index, x[:2])
        torch.testing.assert_close(pred["baseline"], torch.tensor([[0.0, 1.8], [0.0, 1.8]]))

    def test_index_ignores_validation_vectors_even_in_shared_cache(self):
        groups = [
            [(2, "b.jpg", 1.0, 2.0, 0, "a"), (3, "c.jpg", 2.0, 3.0, 1, "b")],
            [(4, "d.jpg", 3.0, 4.0, 1, "a")],
        ]
        profile = dict(environment=dict(encoder=CACHE_VERSION))
        run = r.cache_key(profile)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            report = folder / "acceleration" / run / "archive"
            report.mkdir(parents=True)
            cfg = dict(
                preset="archive",
                data=fingerprint(groups),
                train=2,
                validation=1,
                acceleration=profile,
            )
            (report / "report.json").write_text(json.dumps(dict(config=cfg)))
            dbfile = folder / f"features-ov-{run}.sqlite3"
            with sqlite3.connect(dbfile) as db:
                db.executescript("""CREATE TABLE features(id PRIMARY KEY, vector);
                    CREATE TABLE samples(id,shard,val);CREATE TABLE labels(id,seq);
                    INSERT INTO samples VALUES(2,0,0),(3,0,0),(4,0,1);
                    INSERT INTO labels VALUES(2,'s'),(3,'t'),(4,'u');""")
                for i in (2, 3, 4):
                    x = torch.full((1024,), float(i if i < 4 else 999))
                    db.execute("INSERT INTO features VALUES (?,?)", (i, x.numpy().tobytes()))
            db.close()
            with (
                patch.object(r, "RUNS", folder),
                patch.object(r, "selection", return_value=groups),
                patch.object(r, "connect", side_effect=lambda *args, **kw: sqlite3.connect(dbfile)),
            ):
                for rebuild in (True, False):
                    train, index = r.references(run, folder, rebuild)
                    self.assertEqual([row[0] for row in train], [2, 3])
                    torch.testing.assert_close(index["center"], torch.full((1024,), 2.5))
            with self.assertRaises(ValueError):
                r.features(dbfile, [(999,)])
