"""Local sign reader and an experimental language adjustment to geographic consensus."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import random
import re
import sqlite3
import time
import zipfile

from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

from ml.inference.osv5m import get_model, transform
from ml.inference.weights import ModelError
from ml.signs import language, read, OCR_VERSION
from ml.sign_gallery import card, gallery
from ml.sign_location import predict
from ml.training import holdout
from ml.training.catalog import ROOT, RAW
from ml.training.dataset import read_image
from ml.training.features import selection
from ml.training.finetune import haversine_km
from scripts.benchmark import save
from scripts.evaluate import metrics, paired
from scripts.retrieve import test_data

DEST = ROOT / "artifacts" / "step6"
SEED = 600


def check():
    examples = [
        ("ESTACIONAMIENTO PROHIBIDO", "es"),
        ("BAUSTELLE EINFAHRT VERBOTEN", "de"),
        ("NO PARKING AT ANY TIME", "en"),
        ("PROIBIDO ESTACIONAR", "pt"),
        ("Acceso exclusivo para residentes de la ciudad", "es"),
        ("STOP", None),
    ]
    cards = []
    for text, expected in examples:
        im = Image.new("RGB", (1080, 212), "#154f83")
        draw = ImageDraw.Draw(im)
        draw.rounded_rectangle((14, 14, 1066, 198), radius=14, outline="white", width=4)
        draw.text(
            (540, 106),
            text,
            fill="white",
            font=ImageFont.load_default(size=32 if len(text) > 30 else 48),
            anchor="mm",
        )
        lines = read(im)
        clue = language(lines)
        print(f"{text} | {clue['name']} | {clue['reason']}", flush=True)
        cards.append(card(im, "Synthetic sign", lines, clue, []))
        if clue["code"] != expected:
            raise ValueError(f"Unexpected language for {text}. Check OCR installation.")
    gallery(
        DEST / "check.html",
        "Sign reader check",
        "Four sign phrases, one sentence and a deliberately ambiguous sign.",
        cards,
    )
    print(f"GeoAI OCR check passed. Preview: {DEST / 'check.html'}")


def analyze_photo(path):
    with Image.open(path, formats=("JPEG", "PNG", "WEBP")) as raw:
        if raw.width * raw.height > 40_000_000 or min(raw.size) < 32:
            raise ValueError(
                "Choose a photo with sides of at least 32 pixels and at most 40 megapixels."
            )
        im = ImageOps.exif_transpose(raw).convert("RGB")
    lines = read(im)
    clue = language(lines)
    print(f"Language: {clue['name']} | {clue['reason']}")
    model = get_model()
    with torch.inference_mode():
        output = predict(model, model.encode(transform(im)[None]), [clue["code"]])
    points = {k: v[0].tolist() for k, v in output.items()}
    notes = [f"{k.replace('_', ' ').title()}  {a:.4f}, {b:.4f}" for k, (a, b) in points.items()]
    print("\n".join(notes))
    save(DEST / "photo.json", dict(lines=lines, clue=clue, locations=points))
    gallery(
        DEST / "photo.html",
        "Your photo",
        "Experimental predictions in latitude, longitude.",
        [card(im, "Input photo", lines, clue, notes)],
    )
    print(f"Local preview: {DEST / 'photo.html'}")


def scan(rows, db, archive):
    db.execute(
        "CREATE TABLE IF NOT EXISTS ocr(version TEXT, id INTEGER, result TEXT, PRIMARY KEY(version,id))"
    )
    records = []
    start, new = time.monotonic(), 0
    for i, row in enumerate(rows, 1):
        hit = db.execute(
            "SELECT result FROM ocr WHERE version=? AND id=?", (OCR_VERSION, row[0])
        ).fetchone()
        if hit is None:
            with read_image(archive, row[1]) as image:
                lines = read(image)
            with db:
                db.execute(
                    "INSERT INTO ocr VALUES (?,?,?)",
                    (OCR_VERSION, row[0], json.dumps(lines, allow_nan=False)),
                )
            new += 1
        else:
            lines = json.loads(hit[0])
        records.append(dict(id=str(row[0]), lines=lines, clue=language(lines)))
        if i == 1 or i % 64 == 0 or i == len(rows):
            print(
                f"OCR {i:,}/{len(rows):,} | new {new:,} | cached {i - new:,} | {time.monotonic() - start:.1f} s",
                flush=True,
            )
    return records


def evaluate(run, limit):
    print("Checking the existing Test 04 files and feature cache ...", flush=True)
    rows, features, previous = test_data(run, selection("archive")[0])
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    if limit:
        order = order[:limit]
    subset = [rows[i] for i in order]
    folder = DEST / run / f"sample-{len(subset)}"
    folder.mkdir(parents=True, exist_ok=True)
    with (
        closing(sqlite3.connect(DEST / "test04.sqlite3")) as db,
        zipfile.ZipFile(RAW / holdout.ARCHIVE) as z,
    ):
        records = scan(subset, db, z)
    codes = [r["clue"]["code"] for r in records]
    counts = Counter(r["clue"]["name"] for r in records if r["clue"]["code"])
    retained = sum(bool(r["lines"]) for r in records)
    print(
        f"Photos with retained text: {retained:,}/{len(records):,} | language clues: {sum(counts.values()):,}"
    )
    print("Languages:", dict(counts), flush=True)
    print("Scoring the same images with and without the language adjustment ...", flush=True)
    output = predict(get_model(), features[order], codes)
    truth = torch.tensor([[r[2], r[3]] for r in subset], dtype=torch.float64)
    errors = {k: haversine_km(v, truth).numpy() for k, v in output.items()}
    changed = (output["consensus"] != output["with_text"]).any(dim=1).tolist()
    if any(moved and code is None for moved, code in zip(changed, codes)):
        raise ValueError("A prediction changed without a language clue.")
    diff = paired(errors["consensus"], errors["with_text"], [row[6] for row in subset])
    summary = {k: metrics(v) for k, v in errors.items()}
    for name, m in summary.items():
        print(
            f"{name:10} | GeoScore {m['geoscore']:.2f} | median {m['median_km']:.2f} km | "
            f"within 25 km {m['within_25km_pct']:.2f}% | within 200 km {m['within_200km_pct']:.2f}%"
        )
    for i, r in enumerate(records):
        r.update(moved=changed[i], error_km={k: float(v[i]) for k, v in errors.items()})
    print(
        f"Text vs consensus | {sum(changed)} moved | GeoScore {diff['geoscore_delta']:+.2f} | "
        f"within 25 km {diff['gained_25km']} gained, {diff['lost_25km']} lost"
    )
    if sum(changed) < 20:
        print("Few predictions changed. Treat this as a coverage check.")
    else:
        lo, hi = diff["bootstrap_95_pct"]
        print(f"Paired 95% interval [{lo:+.2f}, {hi:+.2f}]")
    save(
        folder / "report.json",
        dict(
            run=run,
            seed=SEED,
            source=previous["sample_fingerprint"],
            version=OCR_VERSION,
            images=len(records),
            retained_text=retained,
            languages=dict(counts),
            moved=sum(changed),
            metrics=summary,
            paired=diff,
            records=records,
        ),
    )
    examples = [i for i, r in enumerate(records) if r["lines"]]
    examples.sort(key=lambda i: (not changed[i], not codes[i]))
    cards = []
    with zipfile.ZipFile(RAW / holdout.ARCHIVE) as archive:
        for i in examples[:24] or [0]:
            with read_image(archive, subset[i][1]) as im:
                notes = [
                    f"{k.replace('_', ' ').title()} error  {v[i]:,.1f} km"
                    for k, v in errors.items()
                ]
                cards.append(
                    card(
                        im,
                        f"Test 04 · {subset[i][0]}",
                        records[i]["lines"],
                        records[i]["clue"],
                        notes,
                    )
                )
    gallery(
        folder / "gallery.html",
        f"Test 04 · {len(records):,} photos",
        f"{retained} retained text · {sum(counts.values())} language clues · {sum(changed)} changed predictions. "
        "Showing up to 24 examples with changed predictions first.",
        cards,
    )
    print(f"Report: {folder / 'report.json'}")
    print(f"Gallery: {folder / 'gallery.html'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("check")
    photo = commands.add_parser("photo")
    photo.add_argument("--image", required=True, type=Path)
    test = commands.add_parser("evaluate")
    test.add_argument("--run", required=True)
    test.add_argument(
        "--limit", default=512, type=int, help="Sample size. Use 0 for all Test 04 photos."
    )
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    DEST.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(DEST / "reader.lock", timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        if args.action == "check":
            check()
        elif args.action == "photo":
            analyze_photo(args.image)
        else:
            if not re.fullmatch("[0-9a-f]{20}", args.run) or args.limit < 0:
                parser.error("Use the accelerated archive run ID and a nonnegative limit.")
            evaluate(args.run, args.limit)
    print("Website and weights unchanged.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Repeat the command to reuse completed OCR results.")
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Missing {exc.name}. Run uv sync --locked --extra ml --extra ocr."
        ) from exc
    except (OSError, RuntimeError, ValueError, KeyError, ModelError, sqlite3.Error) as exc:
        raise SystemExit(f"Sign reader stopped. {exc}") from exc
