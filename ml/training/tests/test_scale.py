"""No downloads or user images needed for the Step 9 regression suite."""

from contextlib import closing, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock
import zipfile

from PIL import Image
import torch

from ml import retrieval
from ml.training import catalog, scale
from scripts import scale as cli


class ScaleTests(unittest.TestCase):
    def test_streaming_topk_matches_one_matrix(self):
        rng = torch.Generator().manual_seed(82)
        x = torch.randn(177, 32, generator=rng)
        q = torch.randn(17, 32, generator=rng)
        rows = [(i, str(i), float(i % 55), float(i), str(i % 87)) for i in range(len(x))]
        center, mat = retrieval.fit(x)
        ref = retrieval.search(mat, center, torch.arange(len(rows)) % 87, q)
        parts = [(x[a:b], rows[a:b]) for a, b in [(0, 4), (4, 105), (105, 177)]]
        streamed = scale.search_blocks(q, center, parts, batch_size=4)
        expected = (retrieval.normalized(q - center) @ mat.T).topk(64, dim=1)
        torch.testing.assert_close(streamed.scores, expected.values)
        torch.testing.assert_close(streamed.ids, expected.indices)
        gps, weights = scale.neighbors(streamed)
        torch.testing.assert_close(weights, ref.weights)
        torch.testing.assert_close(gps[:, :, 1], ref.index.double())

    def test_duplicate_sequence_across_archives(self):
        q = torch.tensor([[1.0, 0.0]])
        rows = [(1, "", 1.0, 0.0, "same"), (2, "", 2.0, 0.0, "same"), (3, "", 3.0, 0.0, "other")]
        bank = torch.tensor([[1.0, 0.0], [1.0, 0.01], [1.0, 0.02]])
        candidates = scale.search_blocks(
            q, torch.zeros(2), [(bank[:1], rows[:1]), (bank[1:], rows[1:])]
        )
        gps, w = scale.neighbors(candidates)
        self.assertEqual(gps[0, w[0] > 0, 0].tolist(), [1.0, 3.0])
        self.assertAlmostEqual(w.sum().item(), 1.0, places=6)

    def test_exclusions_and_validation_guard(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE metadata(version);
                CREATE TABLE shards(shard);
                INSERT INTO shards VALUES (2);
                CREATE TABLE labels(id,lat,lon,seq,val,country,cell);
                CREATE TABLE samples(id,shard,member,digest,val,ordinal);
                CREATE TABLE val_sequences(seq);
            """)
            db.execute("INSERT INTO metadata VALUES (?)", (catalog.VERSION,))
            for i in range(5):
                db.execute(
                    "INSERT INTO labels VALUES (?,1,2,?,?,'XY',42)", (i, str(i), int(i == 4))
                )
                db.execute(
                    "INSERT INTO samples VALUES (?,2,'a',?,?,?)", (i, bytes([i]), int(i == 4), i)
                )
            banned = scale.Exclusions({0}, {"1"}, {bytes([2])})
            ref, reasons = cli.catalog_rows(db, 2, banned)
            self.assertEqual([row[0] for row in ref], [3])
            self.assertEqual(reasons, dict(test_id=1, test_sequence=1, test_bytes=1, validation=1))
            db.execute("INSERT INTO val_sequences VALUES ('3')")
            with self.assertRaisesRegex(ValueError, "validation"):
                cli.catalog_rows(db, 2, banned)
            with self.assertRaisesRegex(ValueError, "not registered"):
                cli.catalog_rows(db, 3, banned)

    def test_interrupt_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path = Path(tmp) / "vectors.sqlite3"
            photos = Path(tmp) / "01.zip"
            rows = [(i, f"{i}.jpg") for i in range(3)]
            with zipfile.ZipFile(photos, "w") as z:
                for i, name in rows:
                    buf = BytesIO()
                    Image.new("RGB", (90, 88), (100, i, 70)).save(buf, "JPEG")
                    z.writestr(name, buf.getvalue())
            encoder = Mock()
            encoder.encode.side_effect = [
                torch.ones(2, 1024),
                KeyboardInterrupt(),
                torch.full((1, 1024), 2.0),
            ]
            args = (path, "abc", rows, photos, encoder)
            with self.assertRaises(KeyboardInterrupt):
                scale.encode(*args, chunk=2)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                scale.stored(path, "abc", 3)
            scale.encode(*args, chunk=2)
            scale.encode(*args, chunk=2)
            self.assertEqual(encoder.encode.call_count, 3)
            self.assertEqual(scale.stored(path, "abc", 3)[:, 0].tolist(), [1.0, 1.0, 2.0])
            with self.assertRaises(ValueError):
                scale.stored(path, "changed", 3)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("UPDATE blocks SET vec=zeroblob(4096) WHERE start=2")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                scale.stored(path, "abc", 3)
            with self.assertRaisesRegex(ValueError, "verification"):
                scale.encode(*args)

    def test_identity_changes_with_membership_and_device(self):
        rows = [(1, "a"), (2, "b")]
        values = [
            scale.identity("gpu", 0, rows),
            scale.identity("cpu", 0, rows),
            scale.identity("gpu", 1, rows),
            scale.identity("gpu", 0, rows[::-1]),
        ]
        self.assertEqual(len(set(values)), 4)

    def test_reference_size_comparison(self):
        rows = [(1, "a", 0.0, 0.0, 1, "", "a"), (2, "b", 0.0, 0.0, 1, "", "b")]

        def guess(km):
            return torch.tensor([[0.0, km / 111], [0.0, 0.0]])

        outputs = dict(fusion=guess(80), fusion_00=guess(40), fusion_expanded=guess(10))
        with redirect_stdout(StringIO()):
            result = cli.compare(outputs, rows, guess(0))
        self.assertEqual(result["paired"]["fusion_expanded_vs_fusion_00"]["gained_25km"], 1)
        self.assertGreater(result["paired"]["fusion_expanded_vs_fusion"]["geoscore_delta"], 0)
