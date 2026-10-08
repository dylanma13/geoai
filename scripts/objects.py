"""GeoAI Step 7. Compare original predictions, center crops and object-centered crops."""

import argparse
from collections import Counter
from contextlib import closing, nullcontext
import json
from pathlib import Path
import random
import re
import sqlite3
import time
import zipfile

import numpy as np
from PIL import Image, ImageOps
import torch

from ml.inference.osv5m import get_model, transform
from ml.objects import Detector, VERSION, DIGEST, WEIGHT, install, plan, predict, zooms
from ml.object_gallery import card, gallery, panel
from ml.training import holdout
from ml.training.catalog import ROOT, RAW
from ml.training.dataset import read_image
from ml.training.features import selection
from ml.training.finetune import haversine_km
from scripts.benchmark import save, trial
from scripts.evaluate import metrics, paired
from scripts.retrieve import test_data

DEST = ROOT / "artifacts" / "step7"
SEED = 600


def photo(path):
    with Image.open(path, formats=("JPEG", "PNG", "WEBP")) as raw:
        if raw.width * raw.height > 40_000_000 or min(raw.size) < 32:
            raise ValueError(
                "Choose a photo with sides of at least 32 pixels and at most 40 megapixels."
            )
        image = ImageOps.exif_transpose(raw).convert("RGB")
    info = plan(image.size, Detector().detect(image))
    model = get_model()
    with torch.inference_mode():
        output = predict(model, model.encode(transform(image)[None]), [zooms(image, info, model)])
    info["predictions"] = {k: v[0].tolist() for k, v in output.items()}
    print("Detections:", dict(Counter(o["label"] for o in info["objects"])))
    notes = [
        f"{k.replace('_', ' ').title()}  {a:.4f}, {b:.4f}"
        for k, (a, b) in info["predictions"].items()
    ]
    print("\n".join(notes))
    save(DEST / "photo.json", info)
    gallery(
        DEST / "photo.html",
        "Your photo",
        "Experimental estimates in latitude, longitude.",
        [card(image, "Input photo", info, notes)],
    )
    print(f"Local preview: {DEST / 'photo.html'}")


def unpack(result):
    data, blob = result
    info = json.loads(data)
    pair = None
    if info["crops"]:
        if blob is None or len(blob) != 2 * 1024 * 4:
            raise ValueError("Incomplete Step 7 cache entry. Move the Step 7 SQLite file aside.")
        pair = torch.from_numpy(np.frombuffer(blob, dtype="<f4").copy().reshape(2, 1024))
        if not torch.isfinite(pair).all():
            raise ValueError("Non-finite cached crop features")
    return info, pair


def scan(rows, db, archive, detector, encoder):
    db.execute(
        "CREATE TABLE IF NOT EXISTS crops(version TEXT, id INTEGER, info TEXT, pair BLOB, PRIMARY KEY(version,id))"
    )
    records, pairs = [], []
    start, new, targets = time.monotonic(), 0, 0
    for i, row in enumerate(rows, 1):
        hit = db.execute(
            "SELECT info,pair FROM crops WHERE version=? AND id=?", (VERSION, row[0])
        ).fetchone()
        if hit is None:
            with read_image(archive, row[1]) as image:
                record = plan(image.size, detector.detect(image))
                pair = zooms(image, record, encoder)
            blob = None if pair is None else pair.numpy().astype("<f4", copy=False).tobytes()
            with db:
                db.execute(
                    "INSERT INTO crops VALUES (?,?,?,?)",
                    (VERSION, row[0], json.dumps(record), blob),
                )
            new += 1
        else:
            record, pair = unpack(hit)
        records.append(dict(id=str(row[0]), **record))
        pairs.append(pair)
        targets += pair is not None
        if i == 1 or i % 32 == 0 or i == len(rows):
            print(
                f"Scanned {i:,}/{len(rows):,} | new {new:,} | cached {i - new:,} | targets {targets:,} | "
                f"{time.monotonic() - start:.1f} s",
                flush=True,
            )
    return records, pairs


def compare(output, rows, records):
    truth = torch.tensor([[r[2], r[3]] for r in rows], dtype=torch.float64)
    errors = {k: haversine_km(v, truth).numpy() for k, v in output.items()}
    summary = {k: metrics(v) for k, v in errors.items()}
    for name, m in summary.items():
        print(
            f"{name:11} | GeoScore {m['geoscore']:.2f} | median {m['median_km']:.2f} km | "
            f"within 25 km {m['within_25km_pct']:.2f}% | within 200 km {m['within_200km_pct']:.2f}%"
        )
    comparisons = {}
    for a, b in (
        ("consensus", "center_zoom"),
        ("consensus", "object_zoom"),
        ("center_zoom", "object_zoom"),
    ):
        diff = paired(errors[a], errors[b], [r[6] for r in rows])
        changed = (output[a] != output[b]).any(1).tolist()
        if any(moved and not r["crops"] for moved, r in zip(changed, records, strict=True)):
            raise ValueError("A prediction changed without a crop.")
        diff["moved"] = sum(changed)
        comparisons[f"{b}_vs_{a}"] = diff
        lo, hi = diff["bootstrap_95_pct"]
        print(
            f"{b} vs {a} | {sum(changed)} moved | GeoScore {diff['geoscore_delta']:+.2f} | "
            f"paired 95% interval [{lo:+.2f}, {hi:+.2f}] | within 25 km "
            f"{diff['gained_25km']} gained, {diff['lost_25km']} lost"
        )
    for i, record in enumerate(records):
        record["error_km"] = {k: float(v[i]) for k, v in errors.items()}
        record["predictions"] = {k: v[i].tolist() for k, v in output.items()}
    return summary, comparisons


def evaluate(run, limit, cpu):
    detector = Detector()
    print("Verifying Test 04 and loading the existing full-image features ...", flush=True)
    rows, features, previous = test_data(run, selection("archive")[0])
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    if limit:
        order = order[:limit]
    subset = [rows[i] for i in order]
    sample = f"sample-{len(subset)}"
    old = ROOT / "artifacts" / "step6" / run / sample / "report.json"
    ocr = json.loads(old.read_text(encoding="utf-8")) if old.is_file() else None
    if ocr and [r["id"] for r in ocr["records"]] != [str(row[0]) for row in subset]:
        raise ValueError("Step 6 sample differs. Check the selected run and dataset.")
    model = get_model()
    if cpu:
        context, label = nullcontext(model), "PyTorch CPU"
    else:
        from scripts.accelerate import selected, cache_key
        from ml.training.accelerated import AcceleratedEncoder

        profile = selected()
        if not profile or cache_key(profile) != run:
            raise ValueError("Use --cpu or the matching qualified encoder for this run.")
        context, label = AcceleratedEncoder(profile, trial), profile["label"]
    mode = "cpu" if cpu else "accelerated"
    folder = DEST / run / (sample + "-cpu" if cpu else sample)
    folder.mkdir(exist_ok=True, parents=True)
    print(f"Detector: YOLOX-S CPU | crop encoder: {label}", flush=True)
    with (
        closing(sqlite3.connect(folder.parent / f"test04-{mode}.sqlite3")) as db,
        zipfile.ZipFile(RAW / holdout.ARCHIVE) as archive,
        context as encoder,
    ):
        records, pairs = scan(subset, db, archive, detector, encoder)
    counts = Counter(o["label"] for r in records for o in r["objects"])
    detected = sum(bool(r["objects"]) for r in records)
    targets = sum(bool(r["crops"]) for r in records)
    print(
        f"Photos with street objects: {detected:,}/{len(records):,} | eligible for both crops: {targets:,}"
    )
    print("Detections:", dict(counts))
    results = predict(model, features[order], pairs)
    summary, contrasts = compare(results, subset, records)
    if ocr:
        for key in ("baseline", "consensus"):
            if abs(summary[key]["geoscore"] - ocr["metrics"][key]["geoscore"]) > 0.005:
                raise ValueError(
                    "GeoScore differs from Step 6. Check the encoder and cached features."
                )
        print("Step 6 sample IDs and baseline/consensus GeoScores reproduced.")
    save(
        folder / "report.json",
        dict(
            run=run,
            seed=SEED,
            source=previous["sample_fingerprint"],
            version=VERSION,
            detector_sha256=DIGEST,
            encoder=label,
            weight=WEIGHT,
            images=len(subset),
            detected=detected,
            eligible=targets,
            detections=dict(counts),
            metrics=summary,
            paired=contrasts,
            records=records,
        ),
    )
    render(folder / "gallery.html", subset, records, results, summary, contrasts, label)
    print(f"Report: {folder / 'report.json'}\nGallery: {folder / 'gallery.html'}")


def render(path, subset, records, results, summary, contrasts, label):
    detected = sum(bool(r["objects"]) for r in records)
    targets = sum(bool(r["crops"]) for r in records)
    examples = [i for i, r in enumerate(records) if r["objects"]]
    examples.sort(
        key=lambda i: (
            not records[i]["crops"],
            torch.equal(results["object_zoom"][i], results["center_zoom"][i]),
        )
    )
    cards = []
    with zipfile.ZipFile(RAW / holdout.ARCHIVE) as archive:
        for i in examples[:20] or [0]:
            with read_image(archive, subset[i][1]) as im:
                notes = [
                    f"{k.replace('_', ' ').title()} error  {v:,.1f} km"
                    for k, v in records[i]["error_km"].items()
                ]
                cards.append(card(im, f"Test 04 · {subset[i][0]}", records[i], notes))
    gallery(
        path,
        f"Test 04 · {len(subset):,} photos",
        f"{detected} photos with street objects · {targets} eligible for zoom. "
        "Up to 20 examples, with disagreements between crops first.",
        cards,
        panel(summary, contrasts, label),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("setup")
    single = actions.add_parser("photo")
    single.add_argument("--image", type=Path, required=True)
    test = actions.add_parser("evaluate")
    test.add_argument("--run", required=True)
    test.add_argument("--limit", type=int, default=512, help="0 selects the entire test archive.")
    test.add_argument("--cpu", action="store_true", help="Use PyTorch CPU for both crops.")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    DEST.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(DEST / "objects.lock", timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        if args.action == "setup":
            install()
            Detector().detect(Image.new("RGB", (640, 360), "#808080"))
            print("YOLOX-S checksum and CPU inference passed.")
        elif args.action == "photo":
            photo(args.image)
        else:
            if not re.fullmatch("[0-9a-f]{20}", args.run) or args.limit < 0:
                parser.error("Use the accelerated archive run ID and a nonnegative limit.")
            evaluate(args.run, args.limit, args.cpu)
    print("Website and geolocation weights unchanged.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Repeat the command to reuse completed images.")
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Missing {exc.name}. Run uv sync --locked --extra ml --extra ocr."
        ) from exc
    except (OSError, RuntimeError, ValueError, KeyError, sqlite3.Error) as exc:
        raise SystemExit(f"Object check stopped. {exc}") from exc
