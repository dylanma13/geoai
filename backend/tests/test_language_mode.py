"""Step 13.1 regression checks. No OCR downloads or language DLL needed."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.app import studio
from ml import signs
from scripts import portable


class LanguageModeTests(unittest.TestCase):
    def test_basic_mode_does_not_load_lingua(self):
        with (
            patch.object(signs, "find_spec", return_value=None),
            patch.object(signs, "detector") as native,
        ):
            for text, expected in (
                ("No parking", "en"),
                ("Calle sin salida", "es"),
                ("ゴルフクラブ", "ja"),
                ("Central station entrance", None),
            ):
                result = signs.language([dict(text=text, score=0.99)])
                self.assertEqual(result["code"], expected)
            native.assert_not_called()

    def test_native_import_error_keeps_recognized_words(self):
        lines = [{"text": "Central station entrance", "score": 0.99, "box": []}]
        for error in (ImportError("Application Control"), OSError("DLL unavailable")):
            with (
                patch.object(signs, "find_spec", return_value=object()),
                patch.object(signs, "detector", side_effect=error),
                patch.object(signs, "read", return_value=lines),
            ):
                response = studio.inspect_signs(None)
                self.assertIsNone(response["language"]["code"])
                self.assertEqual(response["lines"], lines)

    def test_project_retains_full_model_when_available(self):
        def result(name, value):
            return SimpleNamespace(
                value=value,
                language=SimpleNamespace(name=name, iso_code_639_1=SimpleNamespace(name=name[:2])),
            )

        with (
            patch.object(signs, "find_spec", return_value=object()),
            patch.object(signs, "detector") as native,
        ):
            native.return_value.compute_language_confidence_values.return_value = [
                result("English", 0.91),
                result("German", 0.03),
            ]
            self.assertEqual(
                signs.language([dict(text="Central station entrance", score=0.99)])["code"], "en"
            )

    def test_windows_build_selects_language_mode(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(portable, "WINDOWS", True),
            patch.object(
                portable, "inventory", side_effect=ValueError("stop at inventory")
            ) as files,
        ):
            with self.assertRaisesRegex(ValueError, "stop at inventory"):
                portable.build(Path(tmp) / "demo")
            files.assert_called_once_with(True)

    def test_distribution_excluded(self):
        with TemporaryDirectory() as tmp:
            site = Path(tmp)
            (site / "lingua").mkdir()
            (site / "lingua/example.pyd").write_bytes(b"sample")
            names = [
                "torch",
                "torchvision",
                "fastapi",
                "pillow",
                "uvicorn",
                "onnxruntime",
                "rapidocr",
                "Lingua_language_detector",
                "opencv-python-headless",
            ]
            dists = [
                SimpleNamespace(
                    name=n,
                    version="1",
                    files=["lingua/example.pyd"] if n.startswith("Lingua") else [],
                )
                for n in names
            ]
            lock = {"package": [dict(name=portable.normalized(n), version="1") for n in names]}
            with (
                patch.object(portable, "SITE", site),
                patch.object(portable.tomllib, "load", return_value=lock),
                patch.object(portable.importlib.metadata, "distributions", return_value=dists),
            ):
                self.assertEqual(list(portable.packages(True)), [])
                self.assertEqual(len(list(portable.packages(False))), 1)
