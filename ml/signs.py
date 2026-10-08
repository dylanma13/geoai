"""Local sign reading and conservative language clues. No GPS or country input."""

import math
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
import re
import unicodedata

# Invalidate the raw cache when the detector, preprocessing or overlay policy changes.
OCR_VERSION = "rapid-3.10.1-ppocr6-small-max1280-v1"
OVERLAY = re.compile(
    r"\d{1,3}[.,]\d{3,}|\d{1,2}[:/]\d{2}|\d{2}[-.]\d{2}[-.]\d{2}|"
    r"\b(?:gps|dash\s?cam|blackvue|blackuue|garmin|viofo|nextbase|mapillary|"
    r"gopro|insta360|street\s?view|google|dji|waylens|kph|mph|kmh)\b|"
    r"km\s*/\s*h|\d\s*(?:mph|kph|kmh|dbm|fps)|\d{4,}|[°©@]",
    re.I,
)
PHRASES = {
    "en": (
        "no parking",
        "one way",
        "speed limit",
        "recreation area",
        "road closed",
        "do not enter",
    ),
    "es": (
        "prohibido estacionar",
        "estacionamiento prohibido",
        "limite de velocidad",
        "calle sin salida",
    ),
    "pt": ("proibido estacionar", "sentido unico", "rua sem saida"),
    "fr": ("stationnement interdit", "sens interdit", "vitesse limitee", "sortie de secours"),
    "de": ("einfahrt verboten", "parken verboten", "durchfahrt verboten"),
    "it": ("divieto di sosta", "senso unico", "strada chiusa"),
}
NAMES = dict(
    en="English",
    es="Spanish",
    pt="Portuguese",
    fr="French",
    de="German",
    it="Italian",
    ja="Japanese",
)


@lru_cache(maxsize=1)
def engine():
    import cv2
    import rapidocr
    import onnxruntime as ort

    ort.disable_telemetry_events()
    cv2.setNumThreads(1)
    directory = Path(rapidocr.__file__).parent / "models"
    required = (
        "PP-OCRv6_det_small.onnx",
        "PP-OCRv6_rec_small.onnx",
        "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    )
    if not all((directory / name).is_file() for name in required):
        raise ValueError("Missing bundled RapidOCR models. Reinstall the locked ocr extra.")
    return rapidocr.RapidOCR(
        params={
            "Global.log_level": "error",
            "Det.limit_type": "max",
            "Det.limit_side_len": 1280,
            "EngineConfig.onnxruntime.intra_op_num_threads": 3,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
    )


def read(image):
    """Use original oriented RGB pixels, retaining normalized boxes for the gallery."""
    w, h = image.size
    result = engine()(image)
    lines = []
    for i, raw in enumerate(result.txts or ()):
        text = " ".join(unicodedata.normalize("NFKC", raw).split())[:240]
        score = float(result.scores[i])
        if not text or not math.isfinite(score) or score < 0.65:
            continue
        box = [
            [round(max(0.0, min(1.0, float(x) / w)), 5), round(max(0.0, min(1.0, float(y) / h)), 5)]
            for x, y in result.boxes[i]
        ]
        # Suppress obvious telemetry and strings containing almost no letters.
        if OVERLAY.search(text) or sum(c.isdigit() for c in text) >= 3:
            continue
        if sum(c.isalpha() for c in text) < 2:
            continue
        lines.append(dict(text=text, score=round(score, 5), box=box))
    return lines


@lru_cache(maxsize=1)
def detector():
    from lingua import LanguageDetectorBuilder

    return LanguageDetectorBuilder.from_all_languages_with_latin_script().build()


def language(lines):
    # Score each distinct, high-quality line once. Script alone can be ambiguous.
    parts = list(dict.fromkeys(s["text"].casefold() for s in lines if s["score"] >= 0.85))
    text = " ".join(parts)
    tokens = re.findall(r"[^\W\d_]+", text, re.UNICODE)
    words = " ".join(tokens)

    def abstain(reason):
        return dict(code=None, name="Uncertain", reason=reason)

    if not words:
        return abstain("No reliable words")
    if sum("\u3041" <= c <= "\u30ff" for c in words) >= 3:
        return dict(code="ja", name="Japanese", reason="Kana script")
    if any("\u3400" <= c <= "\u9fff" for c in words):
        return abstain("Han characters alone are ambiguous")
    flat = (
        " "
        + "".join(c for c in unicodedata.normalize("NFD", words) if not unicodedata.combining(c))
        + " "
    )
    hits = [code for code, phrases in PHRASES.items() if any(f" {p} " in flat for p in phrases)]
    if len(hits) == 1:
        return dict(code=hits[0], name=NAMES[hits[0]], reason="Recognized sign phrase")
    if hits:
        return abstain("Multiple language clues")
    if len(set(tokens)) < 2 or sum(map(len, tokens)) < 11:
        return abstain("Too little distinct text")
    if any(c.isalpha() and "LATIN" not in unicodedata.name(c, "") for c in words):
        return abstain("Unsupported or mixed scripts")
    # OCR and the script/phrase clues above are independent of the optional native model.
    if find_spec("lingua") is None:
        return abstain("No matching sign phrase or kana clue")
    try:
        model = detector()
    except (ImportError, OSError):
        return abstain("Optional language model unavailable")
    best, second = model.compute_language_confidence_values(words)[:2]
    if best.value < 0.40 or best.value - second.value < 0.20:
        return abstain("Weak language evidence")
    return dict(
        code=best.language.iso_code_639_1.name.lower(),
        name=best.language.name.title(),
        reason="Language model",
        model_score=round(best.value, 4),
    )
