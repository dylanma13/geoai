"""Small offline checks for crop geometry, cache isolation and prediction parity."""

import io
from contextlib import redirect_stdout, closing
import json
import sqlite3
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

import torch
from PIL import Image

from ml import views, objects
from ml.view_gallery import example, gallery
from scripts import multiview as cli


class ViewTests(unittest.TestCase):
    def test_geometry_and_center_match(self):
        for size in ((640, 359), (401, 601), (512, 512), (1001, 200)):
            w, h = size
            regions = views.boxes(size)
            target = dict(label="car", box=[0.2, 0.2, 0.3, 0.4], score=0.8)
            old = objects.plan(size, [target])
            self.assertEqual(list(regions[0]), old["crops"][0])
            self.assertEqual(len(set(regions)), 3)
            for x, y, r, b in regions:
                self.assertTrue(0 <= x < r <= w and 0 <= y < b <= h)
                self.assertEqual(r - x, b - y)
            if w >= h:
                self.assertEqual((regions[1][0], regions[2][2]), (0, w))
            else:
                self.assertEqual((regions[1][1], regions[2][3]), (0, h))

    def test_pixel_order(self):
        image = Image.new("RGB", (512, 256), "white")
        image.paste("black", (0, 0, 256, 256))
        x = views.pixels(image)
        self.assertEqual(x.shape, (3, 3, 224, 224))
        self.assertLess(float(x[1].max()), float(x[2].min()))
        torch.testing.assert_close(x[1:], views.pixels(image, True))

    def test_new_shortlist_and_batch_boundary(self):
        model = SimpleNamespace(
            classif=lambda x: x[:, :2],
            reg=lambda x: torch.zeros((len(x), 4)),
            cell_center=torch.tensor([[0.0, 0.0], [0.0, 0.5]]),
            cell_size_up=torch.zeros(2, 2),
            cell_size_down=torch.zeros(2, 2),
        )
        features = torch.tensor([[5.0, 0.0]] * 65)
        crops = features[:, None].repeat(1, 3, 1)
        crops[64, :, :] = torch.tensor([0.0, 9.0])
        out = views.predict(model, features, crops)
        old = objects.predict(model, features, [p[:2] for p in crops])
        for key in ("baseline", "consensus", "center_zoom"):
            torch.testing.assert_close(out[key], old[key])
        for method in views.METHODS:
            torch.testing.assert_close(out[method][:64], out["consensus"][:64])
        self.assertEqual(out["fusion"][-1].tolist(), [0.0, 90.0])
        self.assertEqual(out["all_votes"][-1].tolist(), [0.0, 0.0])
        with self.assertRaises(ValueError):
            views.predict(model, features, crops[:3])
        crops[0, 1, 0] = float("inf")
        with self.assertRaises(ValueError):
            views.predict(model, features, crops)

    def test_resume_and_reuse(self):
        image = Image.new("RGB", (400, 240))
        previous = torch.ones(2, 1024)
        encoder = Mock()
        encoder.encode.side_effect = lambda p: torch.ones(len(p), 1024) * 2
        with (
            closing(sqlite3.connect(":memory:")) as db,
            closing(sqlite3.connect(":memory:")) as old,
            patch.object(cli, "read_image", side_effect=lambda *_: image.copy()),
            redirect_stdout(io.StringIO()),
        ):
            old.execute("CREATE TABLE crops(version,id,info,pair)")
            old.execute(
                "INSERT INTO crops VALUES(?,?,?,?)",
                (
                    objects.VERSION,
                    1,
                    json.dumps({"crops": views.boxes(image.size)}),
                    previous.numpy().tobytes(),
                ),
            )
            args = ([(1, "x"), (2, "y")], db, old, None, encoder, "source")
            first = cli.scan(*args)
            self.assertEqual([len(c.args[0]) for c in encoder.encode.call_args_list], [2, 3])
            self.assertEqual(first[:, 0, 0].tolist(), [1.0, 2.0])
            torch.testing.assert_close(cli.scan(*args), first)
            self.assertEqual(encoder.encode.call_count, 2)
            cli.scan(*args[:-1], "other")
            self.assertEqual(encoder.encode.call_count, 4)
            db.execute("UPDATE views SET vec=zeroblob(12288) WHERE id=1")
            with self.assertRaises(ValueError):
                cli.scan(*args)

    def test_sample_mismatch(self):
        with self.assertRaises(ValueError):
            cli.verify_previous({"records": [{"id": "1"}]}, [(2,)])
        with self.assertRaises(ValueError):
            cli.from_blob(b"bad", 3)

    def test_remainder_excludes_entire_sequences(self):
        rows = [(i, "", 0, 0, 0, "", str(i // 2)) for i in range(1300)]
        pilot = cli.sample_order(rows, 512)
        rest = cli.sample_order(rows, 0, True)
        seq = {rows[i][6] for i in pilot}
        self.assertEqual(set(rest), {i for i, row in enumerate(rows) if row[6] not in seq})
        self.assertEqual(cli.sample_order(rows, 10, True), rest[:10])
        with self.assertRaises(ValueError):
            cli.sample_order(rows[:400], 0, True)

    def test_offline_report(self):
        data = example(
            Image.new("RGB", (240, 320)),
            dict(id="</script>", predictions={k: [0, 0] for k in views.METHODS}),
        )
        self.assertFalse(data["landscape"])
        with tempfile.TemporaryDirectory() as temp:
            page = Path(temp) / "preview.html"
            gallery(page, [data], "CPU")
            html = page.read_text(encoding="utf-8")
            self.assertIn(r"\u003c/script>", html)
            self.assertNotIn("@@DATA@@", html)
            self.assertIn("data:image/jpeg;base64", html)
