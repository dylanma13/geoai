"""Step 7 regression tests using only synthetic inputs."""

import io
from contextlib import redirect_stdout
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from ml import objects as obj
from ml.object_gallery import card
from scripts import objects as cli


class ObjectTests(unittest.TestCase):
    def test_yolox_decode_and_nms(self):
        raw = np.zeros((8400, 85), dtype=np.float32)
        # Two overlapping car detections on a 640 x 320 photo.
        for j in [0, 1]:
            raw[j, :5] = [4 - j, 8, np.log(4), np.log(8), 0.9 - j * 0.1]
            raw[j, 7] = 0.9
        raw[2, 4:6] = 1  # person
        raw[3, :5] = [12, 70, 0, 0, 1]  # padding
        raw[3, 7] = 1
        boxes = obj.decode(raw, 640, 320)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0]["label"], "car")
        self.assertAlmostEqual(boxes[0]["score"], 0.81, places=5)
        np.testing.assert_allclose(boxes[0]["box"], [0.025, 0.1, 0.075, 0.3], atol=1e-6)
        raw[0, 0] = np.nan
        with self.assertRaises(ValueError):
            obj.decode(raw, 640, 320)

    def test_fair_crops_near_edge(self):
        info = obj.plan(
            (1000, 500),
            [
                dict(label="car", box=[0.5, 0.5, 0.7, 0.9], score=0.98),
                dict(label="bus", box=[0.80, 0.1, 0.99, 0.40], score=0.61),
                dict(label="stop sign", box=[0, 0, 0.008, 0.014], score=0.8),
            ],
        )
        self.assertEqual(info["target"], 1)
        self.assertEqual(info["crops"], [[325, 75, 675, 425], [650, 0, 1000, 350]])
        self.assertFalse(
            obj.plan((400, 300), [dict(label="car", box=[0, 0, 1, 1], score=0.9)])["crops"]
        )
        self.assertIsNone(obj.zooms(None, obj.plan((100, 100), []), None))

    def test_rerank_respects_fallback_and_control(self):
        model = SimpleNamespace(
            classif=lambda x: x[:, :2],
            reg=lambda x: torch.zeros((len(x), 4)),
            cell_center=torch.tensor([[0.0, 0.0], [0.0, 0.5]]),
            cell_size_up=torch.zeros(2, 2),
            cell_size_down=torch.zeros(2, 2),
        )
        features = torch.tensor([[0.01, 0.0]] * 66)
        pairs = [None] * 65 + [torch.tensor([[5.0, 0.0], [0.0, 5.0]])]
        result = obj.predict(model, features, pairs)
        self.assertTrue(torch.equal(result["consensus"], result["center_zoom"]))
        self.assertTrue(torch.equal(result["consensus"][:65], result["object_zoom"][:65]))
        self.assertEqual(result["object_zoom"][-1].tolist(), [0.0, 90.0])
        with self.assertRaises(ValueError):
            obj.predict(model, features, [])

    def test_resume_with_and_without_target(self):
        detector = Mock()
        detector.detect.side_effect = [[], [dict(label="car", box=[0.1, 0.2, 0.4, 0.4], score=0.9)]]
        encoder = Mock()
        encoder.encode.return_value = torch.randn(2, 1024)
        with (
            sqlite3.connect(":memory:") as db,
            redirect_stdout(io.StringIO()),
            patch.object(
                cli, "read_image", side_effect=lambda *_: Image.new("RGB", (320, 240))
            ) as reader,
        ):
            rows = [(1, "x"), (2, "y")]
            a, first = cli.scan(rows, db, None, detector, encoder)
            b, second = cli.scan(rows, db, None, detector, encoder)
            self.assertEqual(reader.call_count, 2)
            self.assertEqual(a, b)
            self.assertIsNone(second[0])
            torch.testing.assert_close(first[1], second[1])
            self.assertEqual(encoder.encode.call_count, 1)
            with self.assertRaises(ValueError):
                cli.unpack((json.dumps(a[1]), b"short"))

    def test_invalid_model_never_installed(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(obj, "MODEL", Path(folder) / "test.onnx"),
            patch.object(obj, "urlopen", return_value=io.BytesIO(b"wrong")),
        ):
            with self.assertRaises(ValueError):
                obj.install()
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_gallery_escapes_input(self):
        html = card(
            Image.new("RGB", (200, 100)), "<b>x</b>", obj.plan((200, 100), []), ["<script>"]
        )
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;b&gt;", html)
        self.assertIn("No eligible target", html)
