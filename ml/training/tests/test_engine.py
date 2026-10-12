import unittest
from unittest.mock import Mock, patch

from PIL import Image
import torch

from ml.inference import engine
from ml.training import refine
from ml.training.finetune import Heads
from ml.training.tests.test_finetune import toy
from scripts import engine as verify


class EngineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.model = toy()
        self.config = dict(encoder=engine.CACHE_VERSION, recipe=refine.RECIPE, run="id", mode="cpu")
        self.state = dict(
            config=self.config,
            weights=Heads(self.model).snapshot(),
            validation={"geoscore": 3000},
            epoch=2,
        )

    def test_same_rank_as_step10(self):
        x = torch.randn(66, 4)
        actual = torch.cat([engine.rank(self.model, p)[0] for p in x.split(64)])
        torch.testing.assert_close(actual, refine.predict(self.model, x))

    def test_missing_reference_bank_keeps_the_tuned_head_available(self):
        with patch.object(engine.meridian, "BANK") as bank:
            bank.is_file.return_value = False
            self.assertFalse(engine.has_reference_models())
            self.model.encode = Mock(return_value=torch.randn(4, 4))
            with (
                patch.object(engine, "models", return_value=(self.model, self.model, 2)),
                patch.object(engine.regional, "CELLS", len(self.model.cell_center)),
            ):
                out = engine.locate(Image.new("RGB", (80, 60)))
            self.assertIn("combined", out)
            self.assertEqual(out["default"], "balanced")

    def test_bad_config_or_nonfinite(self):
        self.state["weights"]["classif.4.weight"][0, 0] = float("inf")
        with self.assertRaises(ValueError):
            engine.tuned_model(self.model, self.state)
        self.config["encoder"] = "different"
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            engine.tuned_model(self.model, self.state)

    def test_one_encoder_call_and_private_weights(self):
        old = self.model.reg[4].weight.detach().clone()
        self.state["weights"]["reg.4.weight"].add_(0.005)
        tuned = engine.tuned_model(self.model, self.state)
        self.model.encode = Mock(return_value=torch.randn(4, 4))
        with patch.object(engine, "models", return_value=(self.model, tuned, 2)):
            out = engine.locate(Image.new("RGB", (80, 60)))
        self.model.encode.assert_called_once()
        self.assertEqual(tuple(self.model.encode.call_args.args[0].shape), (4, 3, 224, 224))
        self.assertTrue(torch.equal(old, self.model.reg[4].weight))
        self.assertEqual(out["epoch"], 2)
        self.assertAlmostEqual(sum(pt[2] for pt in out["tuned"]["heat"]), 1, places=5)

    def test_report_mismatch(self):
        row = (23, "image", 1.0, 2.0)
        report = dict(
            config=self.config,
            validation=dict(chosen=2, epochs=[dict(epoch=2, metrics=self.state["validation"])]),
            records=[dict(id="23", truth=[1.0, 2.0])],
        )
        with patch.object(verify.scale, "SAMPLE", 1):
            verify.check_records(self.state, report, [row], "id", "cpu")
            report["records"][0]["id"] = "24"
            with self.assertRaises(ValueError):
                verify.check_records(self.state, report, [row], "id", "cpu")

    def test_changed_prediction_blocks_export(self):
        with self.assertRaisesRegex(ValueError, "reproduce"):
            verify.compare(
                self.model,
                torch.randn(1, 4),
                [dict(original=[80.0, 140.0], truth=[1.0, 1.0])],
                "original",
                3000.0,
            )
