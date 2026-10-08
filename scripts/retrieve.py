"""Build the training-only GeoAI index, compare on Test 04, or inspect one local photograph."""

import argparse
from contextlib import closing
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import time
import zipfile

import torch
from PIL import Image, ImageOps

from ml.inference.osv5m import get_model, transform
from ml.inference.weights import ModelError
from ml.retrieval import fit, predict, PARAMETERS, METHODS
from ml.retrieval_gallery import point, render, thumbnail
from ml.training import holdout
from ml.training.catalog import connect, RAW, ROOT, REVISION
from ml.training.dataset import read_image
from ml.training.features import CACHE_VERSION, RUNS, fingerprint, selection
from ml.training.finetune import haversine_km
from scripts.accelerate import cache_key
from scripts.benchmark import save
from scripts.evaluate import OUT, metrics, paired

DEST = ROOT / "artifacts" / "step5"


def features(path, rows):
    if not path.is_file():
        raise ValueError(f"Missing cache {path}. Check the run ID and Step 4 files.")
    values = torch.empty(len(rows), 1024)
    with closing(connect(path, readonly=True)) as db:
        db.execute("BEGIN")
        for i, row in enumerate(rows):
            record = db.execute("SELECT vector FROM features WHERE id=?", (row[0],)).fetchone()
            if not record or len(record[0]) != 4096:
                raise ValueError(f"Missing or damaged feature {row[0]} in {path.name}.")
            values[i] = torch.frombuffer(bytearray(record[0]), dtype=torch.float32)
    if not torch.isfinite(values).all():
        raise ValueError("Cache contains invalid features.")
    return values


def references(run, folder, rebuild):
    report = RUNS / "acceleration" / run / "archive" / "report.json"
    if not report.is_file():
        raise ValueError(f"Cannot find the archive training report at {report}")
    cfg = json.loads(report.read_text(encoding="utf-8"))["config"]
    groups = selection("archive")
    train, val = groups
    if (
        cfg["preset"] != "archive"
        or cfg["data"] != fingerprint(groups)
        or cfg["train"] != len(train)
        or cfg["validation"] != len(val)
        or cache_key(cfg["acceleration"]) != run
        or cfg["acceleration"]["environment"]["encoder"] != CACHE_VERSION
    ):
        raise ValueError(
            "Training split or encoder does not match the run. Check the original project folder."
        )
    with closing(connect(readonly=True)) as db:
        seq = dict(
            db.execute(
                "SELECT s.id,l.seq FROM samples s JOIN labels l USING(id) "
                "WHERE s.shard=0 AND s.val=0"
            )
        )
    if set(seq) != {r[0] for r in train} or set(seq).intersection(r[0] for r in val):
        raise ValueError("Index membership does not match the training partition.")
    codes = {}
    sequence_ids = torch.tensor([codes.setdefault(seq[r[0]], len(codes)) for r in train])
    gps = torch.tensor([[r[2], r[3]] for r in train], dtype=torch.float64)
    identity = dict(version=1, run=run, split=cfg["data"], ids=[r[0] for r in train])
    path = folder / "index.pt"
    if path.is_file() and not rebuild:
        stored = torch.load(path, map_location="cpu", weights_only=True)
        if stored["identity"] != identity:
            raise ValueError("Stale index. Run the build command again.")
        matrix, center = stored["matrix"], stored["center"]
        if (
            matrix.shape != (len(train), 1024)
            or center.shape != (1024,)
            or not torch.isfinite(center).all()
            or not torch.allclose(matrix.norm(dim=1), torch.ones(len(train)), atol=1e-5)
        ):
            raise ValueError("Invalid index. Run the build command again.")
    else:
        print("Building the search index from cached training vectors ...", flush=True)
        center, matrix = fit(features(RUNS / f"features-ov-{run}.sqlite3", train))
        tmp = path.with_suffix(".tmp")
        torch.save(dict(identity=identity, center=center, matrix=matrix), tmp)
        tmp.replace(path)
    print(
        f"Index ready | {len(train):,} training photos | {len(codes):,} sequences | "
        f"{len(val):,} validation photos excluded | {path.stat().st_size / 1e6:.1f} MB",
        flush=True,
    )
    return train, dict(matrix=matrix, center=center, gps=gps, sequences=sequence_ids)


def test_data(run, train):
    # Stay offline. Recompute the exact same test membership checks as Step 4.7.
    for name, (size, digest) in holdout.FILES.items():
        path = RAW / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Need the original Step 4.7 test file {path}")
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                raise ValueError(f"Test checksum failed for {path}")
    rows, _ = holdout.select_rows(RAW / "test.csv", RAW / holdout.ARCHIVE, holdout.training_keys())
    if set(r[0] for r in train).intersection(r[0] for r in rows):
        raise ValueError("Test and index IDs overlap.")
    sample = fingerprint([rows])
    reports = sorted(
        (OUT / run / run).glob("*/report.json"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    for path in reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        if (
            report["run"] == report["cache_key"] == run
            and report["revision"] == REVISION
            and report["test_archive"] == holdout.ARCHIVE
            and report["images"] == len(rows)
            and report["sample_fingerprint"] == sample
        ):
            return rows, features(OUT / f"features-{run}.sqlite3", rows), report
    raise ValueError("No matching Step 4.7 evaluation report for this GPU run. Check --run.")


def closest(matches, i):
    return [
        (j, v)
        for j, v in zip(matches.index[i].tolist(), matches.similarity[i].tolist())
        if math.isfinite(v)
    ][:4]


def compare(run, folder, train, index):
    print("Checking Test 04 against the Step 4.7 report ...", flush=True)
    rows, x, prior = test_data(run, train)
    model = get_model().eval()
    pieces = {name: [] for name in METHODS}
    nearest = []
    print(f"Comparing {len(rows):,} cached queries. No images will be re-encoded.", flush=True)
    # Match Step 4.7 head batch sizes. The distance matrix never covers all queries at once.
    for chunk in x.split(64):
        results, matches = predict(model, index, chunk)
        for name, pos in results.items():
            pieces[name].append(pos)
        nearest.extend(closest(matches, i) for i in range(len(chunk)))
        if len(nearest) % 1024 == 0 or len(nearest) == len(rows):
            print(f"Searched {len(nearest):,}/{len(rows):,}", flush=True)
    positions = {k: torch.cat(v) for k, v in pieces.items()}
    gps = torch.tensor([[r[2], r[3]] for r in rows], dtype=torch.float64)
    errors = {k: haversine_km(v, gps).numpy() for k, v in positions.items()}
    summary = {k: metrics(v) for k, v in errors.items()}
    if any(abs(summary["baseline"][k] - v) > 0.005 for k, v in prior["baseline"].items()):
        raise ValueError(
            "Original model results differ from Step 4.7. Check the caches before comparing."
        )
    sequences = [r[6] for r in rows]
    contrasts = {}
    for target, ref in [("consensus", "baseline"), ("hybrid", "baseline"), ("hybrid", "consensus")]:
        diff = paired(errors[ref], errors[target], sequences)
        diff["moved"] = int((positions[ref] != positions[target]).any(dim=1).sum())
        contrasts[f"{target} vs {ref}"] = diff
    report = dict(
        run=run,
        references=len(train),
        queries=len(rows),
        parameters=PARAMETERS,
        sample_fingerprint=prior["sample_fingerprint"],
        metrics=summary,
        paired=contrasts,
    )
    save(folder / "report.json", report)
    tmp = folder / "predictions.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            ["query_id", "latitude", "longitude", "match_id", "cosine"]
            + [f"{name}_{col}" for name in METHODS for col in ("lat", "lon", "km")]
        )
        for i, row in enumerate(rows):
            j, similarity = nearest[i][0]
            fields = [row[0], row[2], row[3], train[j][0], similarity]
            for name in METHODS:
                fields.extend([*positions[name][i].tolist(), float(errors[name][i])])
            writer.writerow(fields)
    tmp.replace(folder / "predictions.csv")
    print(f"Test 04 | {len(rows):,} photos | Step 4.7 baseline reproduced")
    for name, m in summary.items():
        print(
            f"{name.title():10} | GeoScore {m['geoscore']:.2f} | median {m['median_km']:.2f} km | "
            f"within 25 km {m['within_25km_pct']:.2f}% | within 200 km {m['within_200km_pct']:.2f}%"
        )
    for label, diff in contrasts.items():
        lo, hi = diff["bootstrap_95_pct"]
        print(
            f"{label} | GeoScore {diff['geoscore_delta']:+.2f} | paired 95% interval [{lo:+.2f}, {hi:+.2f}]"
            f" | {diff['moved']:,} moved | within 25 km {diff['gained_25km']} gained, {diff['lost_25km']} lost"
        )
    examples = []
    with zipfile.ZipFile(RAW / holdout.ARCHIVE) as archive:
        for i, row in enumerate(rows[:8]):
            with read_image(archive, row[1]) as im:
                examples.append(
                    (
                        thumbnail(im),
                        f"Test {row[0]} · {point(row[2:4])}",
                        nearest[i],
                        [f"{k.title()}  {errors[k][i]:,.1f} km" for k in METHODS],
                    )
                )
    render(folder / "gallery.html", f"Test 04 · {len(rows):,} photos", train, examples, summary)
    print(f"Report: {folder / 'report.json'}")
    print(f"Gallery: {folder / 'gallery.html'}")


def photo(path, folder, train, index):
    if not path or not path.is_file():
        raise ValueError("Provide a local JPEG, PNG or WebP using --image.")
    model = get_model()
    with Image.open(path, formats=("JPEG", "PNG", "WEBP")) as raw, torch.inference_mode():
        if raw.width * raw.height > 40_000_000:
            raise ValueError("Resize the image to 40 megapixels or fewer.")
        im = ImageOps.exif_transpose(raw).convert("RGB")
        src = thumbnail(im)
        output, matches = predict(model, index, model.encode(transform(im)[None]))
    labels = [f"{k.title()}  {point(pos[0].tolist())}" for k, pos in output.items()]
    print("\n".join(labels))
    render(
        folder / "photo.html",
        "Visual matches",
        train,
        [(src, "Your photo", closest(matches, 0), labels)],
    )
    print(f"Local preview: {folder / 'photo.html'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "evaluate", "photo"])
    parser.add_argument(
        "--run", required=True, help="20-character ID from the accelerated archive run"
    )
    parser.add_argument("--image", type=Path, help="Photo for the photo command only")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{20}", args.run):
        parser.error("Provide a 20-character archive run ID.")
    if (args.action == "photo") != (args.image is not None):
        parser.error("Use --image only with the photo command. It is required there.")
    start = time.perf_counter()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    folder = DEST / args.run
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(RUNS / "training.lock", timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        train, index = references(args.run, folder, args.action == "build")
        if args.action == "evaluate":
            compare(args.run, folder, train, index)
        elif args.action == "photo":
            photo(args.image, folder, train, index)
    print(f"Retrieval complete in {time.perf_counter() - start:.1f} s. Website unchanged.")


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        sqlite3.Error,
        ModelError,
        zipfile.BadZipFile,
    ) as exc:
        raise SystemExit(f"Retrieval stopped. {exc}") from exc
