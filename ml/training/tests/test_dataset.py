"""Small offline fixtures. No archive downloads, existing datasets or model weights required."""

import csv
import tempfile
import unittest
import zipfile
from contextlib import closing
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from ml.training.catalog import build_index, connect, relative, tile_id, validation_tile
from ml.training.download import selection, transfer
from ml.training.prepare import register


def photo(red):
    dst = BytesIO()
    Image.new("RGB", (64, 64), (red, 5, 20)).save(dst, "JPEG")
    return dst.getvalue()


class TestDataset(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_official_test_excluded(self):
        self.assertEqual(len(selection(98)), 99)
        self.assertFalse(any("test" in k for k in selection(98)))
        for n in (0, 99):
            with self.assertRaises(ValueError):
                selection(n)

    def test_resume(self):
        target = self.root / "file.part"
        target.write_bytes(b"first")
        r = BytesIO(b"last")
        r.status = 206
        r.headers = {"Content-Range": "bytes 5-8/9"}
        with patch("ml.training.download.urlopen", return_value=r) as mock:
            transfer("https://example.org/data", target, 9)
        self.assertEqual(mock.call_args.args[0].get_header("Range"), "bytes=5-")
        self.assertEqual(target.read_bytes(), b"firstlast")

    def test_bad_range_preserves_partial(self):
        target = self.root / "file.part"
        target.write_bytes(b"first")
        r = BytesIO(b"last")
        r.status = 206
        r.headers = {"Content-Range": "bytes 0-3/9"}
        with patch("ml.training.download.urlopen", return_value=r), self.assertRaises(ValueError):
            transfer("https://example.org/data", target, 9)
        self.assertEqual(target.read_bytes(), b"first")

    def test_labels_and_loader(self):
        train, val = [
            next(i for i in range(-89, 90) if validation_tile(tile_id(i, 1)) == flag)
            for flag in (False, True)
        ]
        meta, path = self.root / "labels.csv", self.root / "db.sqlite3"
        with meta.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["id", "latitude", "longitude", "country", "sequence", "quadtree_10_1000"]
            )
            writer.writerows(
                [
                    [1, train, 1, "NA", "one", 0],
                    [2, val, 1, "CA", "mixed", 11398],
                    [3, train, 1, "CA", "mixed", 1],
                    [4, train, 1, "NA", "other", 3],
                    [5, train, 1, "NA", "broken", 2],
                    [6, 91, 1, "NA", "six", 1],
                    [7, train, 1, "NA", "seven", 11399],
                ]
            )
        build_index(meta, path)
        with closing(connect(path)) as db:
            for number, pairs in enumerate(
                (
                    [
                        (3, photo(0)),
                        (1, photo(30)),
                        (4, photo(30)),
                        (5, b"invalid"),
                        (6, photo(0)),
                        (7, photo(0)),
                    ],
                    [(2, photo(200)), (1, photo(25))],
                )
            ):
                p = self.root / relative(number)
                p.parent.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(p, "w") as z:
                    for ident, data in pairs:
                        z.writestr(f"{number:02}/{ident}.jpg", data)
                register(db, number, p)
            self.assertEqual(
                db.execute("SELECT id,val FROM samples ORDER BY id").fetchall(), [(1, 0), (2, 1)]
            )
            self.assertEqual(db.execute("SELECT count(*) FROM rejects").fetchone()[0], 6)
            self.assertEqual(db.execute("SELECT invalid FROM metadata").fetchone()[0], 2)
        from ml.training.dataset import GeoDataset

        trainset = GeoDataset("train", db_path=path, raw=self.root)
        example = next(iter(trainset))
        self.assertEqual(example["country"], "NA")
        self.assertEqual(tuple(example["image"].shape), (3, 224, 224))
        valset = GeoDataset("val", db_path=path, raw=self.root)
        self.assertEqual(next(iter(valset))["cell"], 11398)
