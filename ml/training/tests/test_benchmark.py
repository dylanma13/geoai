"""Check geographic parity and ranking without any local model or training data."""

from types import SimpleNamespace
import unittest

import torch

from scripts.benchmark import agrees, compare, recommend


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.base = SimpleNamespace(
            classif=lambda x: x[:, :2],
            reg=lambda x: x[:, 2:3].expand(-1, 4),
            cell_center=torch.tensor([[0.0, 0.0], [0.5, 0.5]]),
            cell_size_up=torch.full((2, 2), 0.1),
            cell_size_down=torch.full((2, 2), 0.1),
        )
        self.x = torch.tensor([[1.0, 0.99999, 0.0], [0.0, 1.0, 0.0]])

    def test_exact(self):
        self.assertTrue(agrees(compare(self.base, self.x, self.x)))

    def test_close_features_with_cell_flip(self):
        other = self.x.clone()
        other[0, 0] -= 0.0001
        m = compare(self.base, self.x, other)
        self.assertGreater(m["min_cosine"], 0.99999)
        self.assertEqual(m["cell_changes"], 1)
        self.assertFalse(agrees(m))

    def test_shift_inside_same_cell_and_norm_drift(self):
        other = self.x.clone()
        other[1, 2] += 0.002
        m = compare(self.base, self.x, other)
        self.assertEqual(m["cell_changes"], 0)
        self.assertGreater(m["max_shift_km"], 1.0)
        self.assertFalse(agrees(m))
        self.assertFalse(agrees(compare(self.base, self.x, self.x * 1.1)))

    def test_invalid_vectors(self):
        for invalid in [self.x * float("nan"), self.x[:1]]:
            with self.assertRaises(ValueError):
                compare(self.base, self.x, invalid)

    def test_slow_or_unreliable_results(self):
        rows = [
            dict(label="missing", status="error"),
            dict(label="drift", status="review", speedup=4.0),
            dict(label="marginal", status="pass", speedup=1.04),
        ]
        self.assertEqual(recommend(rows), "PyTorch CPU b4")
        rows += [
            dict(label="good", status="pass", speedup=1.5),
            dict(label="best", status="pass", speedup=1.8),
        ]
        self.assertEqual(recommend(rows), "best")
