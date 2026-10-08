"""Small offline tests. The ocr check separately exercises the bundled vision models."""

import io
import sqlite3
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from types import SimpleNamespace
from PIL import Image
import torch

from ml import signs, sign_location
from scripts import ocr


def line(text, score=0.99):
    return {"text": text, "score": score}


class SignTests(unittest.TestCase):
    def test_too_little_text_or_conflicting(self):
        for items in [
            [],
            [line("STOP")],
            [line("No parking", 0.80)],
            [line("No Parking"), line("Sens interdit")],
            [line("東京大学")],
        ]:
            self.assertIsNone(signs.language(items)["code"])

    def test_clear_signs(self):
        for clue, code in [
            ("NO PARKING", "en"),
            ("Stationnement interdit", "fr"),
            ("DIVIETO DI SOSTA", "it"),
            ("PROIBIDO ESTACIONAR", "pt"),
            ("VELOCIDAD / CALLE SIN SALIDA", "es"),
            ("ゴルフ会員権", "ja"),
        ]:
            self.assertEqual(signs.language([line(clue)])["code"], code)

    def test_overlay_and_numbers(self):
        texts = [
            "N52.4684 E29.2788",
            "079km/h",
            "2020/01/02",
            "BLACKUUE 9999",
            "Garmin",
            "245",
            "Estacionamiento prohibido",
        ]
        fake = SimpleNamespace(
            txts=texts, scores=[0.99] * len(texts), boxes=[[[0, 0], [100, 50]]] * len(texts)
        )
        with patch.object(signs, "engine", return_value=lambda im: fake):
            result = signs.read(Image.new("RGB", (100, 100)))
        self.assertEqual([t["text"] for t in result], [texts[-1]])
        self.assertEqual(result[0]["box"][1], [1.0, 0.5])

    def test_no_change_without_language_and_positive_adjustment(self):
        coords = torch.tensor([[[0.0, 0.0], [0.0, 110.0]]] * 3)
        cells = torch.tensor([[0, 1]] * 3)
        scores = torch.tensor([[0.1, 0.0], [0.1, 0.0], [4.0, 0.0]])
        with patch.object(
            sign_location, "compatibility", side_effect=lambda c, l: float(c == "ES")
        ):
            _, base, changed = sign_location.rerank(
                coords, cells, scores, [None, "es", "es"], {0: {"BE": 50}, 1: {"ES": 100}}
            )
        torch.testing.assert_close(base, coords[:, 0])
        torch.testing.assert_close(changed, torch.tensor([[0.0, 0.0], [0.0, 110.0], [0.0, 0.0]]))

    def test_ocr_resume(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        with (
            patch.object(ocr, "read_image", side_effect=lambda z, m: Image.new("RGB", (64, 64))),
            patch.object(ocr, "read", return_value=[line("No parking")]) as reader,
            redirect_stdout(io.StringIO()),
        ):
            first = ocr.scan([(7, "a")], db, None)
            both = ocr.scan([(7, "a"), (8, "b")], db, None)
            self.assertEqual(first, both[:1])
            self.assertEqual(reader.call_count, 2)
