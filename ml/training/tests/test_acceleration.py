"""Offline tests for device selection, changed predictions, and cache isolation."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import zipfile
from PIL import Image
from ml.training import features

import torch

from ml.training.accelerated import AcceleratedEncoder
from scripts import accelerate as a


def small_heads():
    return SimpleNamespace(
        classif=lambda x: x[:, :2],
        reg=lambda x: torch.zeros((len(x), 4)),
        cell_center=torch.tensor([[0.0, 0.0], [0.0, 0.5]]),
        cell_size_up=torch.zeros(2, 2),
        cell_size_down=torch.zeros(2, 2),
    )


class AccelerationTests(unittest.TestCase):
    def test_flip_distinguishes_gps_error_from_disagreement(self):
        ref = torch.tensor([[1.0, 0.99999], [2.0, 1.0]])
        gpu = ref.clone()
        gpu[0, 0] -= 0.0001
        changes = a.flips(small_heads(), ref, gpu, [(7, "", 0.0, 90.0), (8, "", 0.0, 0.0)])
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["device_error_km"], 0.0)
        self.assertGreater(changes[0]["reference_error_km"], 9900.0)
        self.assertEqual(changes[0]["image_id"], "7")

    def test_static_batches_and_padding(self):
        x = torch.arange(6.0).view(6, 1, 1, 1)
        for batch in (1, 4):

            def mock(part):
                self.assertEqual(len(part), batch)
                return part.flatten(1).expand(-1, 1024).numpy()

            model = AcceleratedEncoder({"batch": batch}, None)
            model.infer = mock
            torch.testing.assert_close(model.encode(x)[:, 0], torch.arange(6.0))

    def test_interrupted_cache_resumes_only_missing_groups(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            path = Path(folder)
            photo = io.BytesIO()
            Image.new("RGB", (224, 224)).save(photo, "JPEG")
            rows = [(i, str(i), 0.0, 0.0, 0) for i in range(5)]
            with zipfile.ZipFile(path / "photos.zip", "w") as archive:
                for row in rows:
                    archive.writestr(row[1], photo.getvalue())
            seen = []

            def infer(x):
                seen.append(len(x))
                if len(seen) == 2:
                    raise KeyboardInterrupt
                return torch.ones(len(x), 1024)

            prepared = []
            with (
                patch.object(features, "RUNS", path),
                patch.object(features, "ARCHIVE", path / "photos.zip"),
            ):

                def run():
                    features.cache_features(
                        SimpleNamespace(encode=infer),
                        [rows],
                        chunk=4,
                        cache=path / "test.db",
                        prepare=lambda: prepared.append(1),
                    )

                with self.assertRaises(KeyboardInterrupt):
                    run()
                run()
                run()
                self.assertEqual(seen, [4, 1, 1])
                self.assertEqual(len(prepared), 2)
                self.assertEqual(len(features.load_split(rows, cache=path / "test.db")), 5)

    def test_cache_identity(self):
        profile = dict(action="GPU32", batch=4, device_name="Example", environment={"v": 1})
        for change in (
            {"action": "CPU32"},
            {"batch": 1},
            {"device_name": "Other"},
            {"environment": {"v": 2}},
        ):
            self.assertNotEqual(a.cache_key(profile), a.cache_key({**profile, **change}))

    def test_rejects_marginal_gain_wrong_device_and_cell_flip(self):
        r = dict(
            action="CPU32",
            batch=4,
            min_cosine=1.0,
            max_relative_l2=0.0,
            max_shift_km=0.1,
            cell_changes=0,
            executed_on=["CPU"],
            status="pass",
            photos_per_second=2.0,
        )
        for change in (
            dict(photos_per_second=1.05),
            dict(executed_on=["GPU"]),
            dict(cell_changes=1),
            dict(max_shift_km=1.1),
            dict(action="CPU"),
        ):
            self.assertIsNone(a.winner([{**r, **change}], 1.0))
        self.assertEqual(a.winner([r], 1.0), r)

    def test_full_workflow_mock_hardware(self):
        rows = [(i, str(i), 0.0, 0.0) for i in range(128)]
        ref = torch.zeros((128, 1024))
        ref[:, 0] = 1.0
        ref[:, 1] = 0.99999

        def worker(folder, action, batch, timeout):
            if action == "export":
                return {}
            n = len(json.loads((folder / "members.json").read_text()))
            vec = ref[:n].clone()
            speed = {"torch": 1.0, "CPU32": 2.0, "GPU32": 10.0, "GPU": 30.0}[action]
            if action == "GPU32" and batch == 4:
                raise RuntimeError("No batch 4 support")
            if action == "GPU":
                self.assertEqual(n, 24)
                vec[0, 0] -= 0.0001
            device = "GPU.0" if action.startswith("GPU") else "CPU"
            return dict(photos_per_second=speed, device_name=device, executed_on=[device]), vec

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(a, "trial", worker),
            patch.object(a, "get_model", small_heads),
            patch.object(a, "selection", return_value=[[], rows]),
            patch.object(a, "environment", return_value={"v": 1}),
            redirect_stdout(io.StringIO()),
            patch.object(a, "PROFILE", Path(folder) / "report.json"),
        ):
            a.qualify(Path(folder))
            report = json.loads(a.PROFILE.read_text())
            self.assertEqual(a.selected()["action"], "GPU32")
            self.assertEqual(a.selected()["batch"], 1)
            self.assertEqual(report["results"][-1]["cell_changes"], 1)
            report["results"][1:] = []
            a.save(a.PROFILE, report)
            self.assertEqual(a.selected()["action"], "CPU32")
            report["results"].clear()
            a.save(a.PROFILE, report)
            self.assertIsNone(a.selected())
            report["complete"] = False
            a.save(a.PROFILE, report)
            with self.assertRaises(ValueError):
                a.selected()
            report.update(complete=True, environment={"v": 2})
            a.save(a.PROFILE, report)
            with self.assertRaises(ValueError):
                a.selected()
