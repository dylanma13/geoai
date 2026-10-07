"""CPU-only tests with a small local model and no network or training archives."""

from types import SimpleNamespace
import unittest

import torch
from torch import nn

from ml.training.features import Split
from ml.training.finetune import (
    Heads,
    decode,
    evaluate,
    haversine_km,
    normalized_target,
    train_epoch,
)


def toy():
    def head(size):
        return nn.Sequential(
            nn.LayerNorm(4),
            nn.Linear(4, 8),
            nn.GroupNorm(2, 8),
            nn.GELU(),
            nn.Linear(8, 8),
            nn.GroupNorm(2, 8),
            nn.GELU(),
            nn.Linear(8, size),
        )

    return SimpleNamespace(
        classif=head(3),
        reg=head(6),
        cell_center=torch.tensor([[0.0, 0.0], [0.0, 0.5], [0.0, -0.5]]),
        cell_size_down=torch.full((3, 2), 0.1),
        cell_size_up=torch.full((3, 2), 0.2),
    )


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.model = toy()
        self.split = Split(
            torch.randn(6, 4),
            torch.tensor([0, 1, 2, 0, 1, 2]),
            torch.tensor([[2.0, 5.0], [1.0, 88.0], [-3.0, -95.0]] * 2, dtype=torch.float64),
        )

    def test_asymmetric_spans(self):
        d = self.split
        y = normalized_target(self.model, d.cells, d.gps)
        reconstructed = decode(self.model, d.cells, torch.atanh(y / 1.2))
        torch.testing.assert_close(reconstructed.double(), d.gps, atol=1e-5, rtol=0)

    def test_dateline(self):
        x = torch.tensor([[0.0, 179.9], [12.0, 34.0]])
        y = torch.tensor([[0.0, -179.9], [12.0, 34.0]])
        km = haversine_km(x, y)
        self.assertAlmostEqual(km[0].item(), 22.24, places=1)
        self.assertEqual(km[1].item(), 0.0)

    def test_no_true_label_leakage(self):
        heads = Heads(self.model)
        for p in heads.parameters():
            p.data.zero_()
        heads.classif[-1].bias.data[1] = 5
        d = Split(torch.zeros(2, 4), torch.zeros(2, dtype=torch.long), torch.zeros(2, 2))
        result = evaluate(self.model, heads, d)
        self.assertEqual(result["cell_accuracy_pct"], 0)
        self.assertGreater(result["median_km"], 10000)

    def test_both_heads_train_and_restore_without_touching_base(self):
        original = self.model.reg[4].weight.detach().clone()
        heads = Heads(self.model)
        before = heads.snapshot()
        optimizer = torch.optim.AdamW(heads.trainable().values(), lr=1e-4)
        summary = train_epoch(self.model, heads, self.split, optimizer, 1, 3)
        self.assertEqual(summary["updates"], 2)
        for key in ("classif.4.weight", "reg.4.weight"):
            self.assertFalse(torch.equal(before[key], heads.snapshot()[key]))
        self.assertTrue(torch.equal(original, self.model.reg[4].weight))
        self.assertFalse(heads.reg[7].weight.requires_grad)
        heads.restore(before)
        for k, v in heads.snapshot().items():
            self.assertTrue(torch.equal(before[k], v))
