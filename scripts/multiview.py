"""GeoAI Step 8. Compare spatial crops on Test 04 or inspect a local photograph."""

import argparse
from contextlib import closing, nullcontext
from hashlib import sha256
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
from ml.objects import VERSION as OBJECT_VERSION
from ml.training import holdout
from ml.training.catalog import ROOT, RAW, connect
from ml.training.dataset import read_image
from ml.training.features import selection, CACHE_VERSION
from ml.training.finetune import haversine_km
from ml.views import predict, boxes, pixels, METHODS, VERSION, VOTE_WEIGHT, FUSION_WEIGHT
from ml.view_gallery import gallery, example
from scripts.benchmark import save, trial
from scripts.evaluate import metrics, paired
from scripts.retrieve import test_data

DEST = ROOT / "artifacts" / "step8"
PREV = ROOT / "artifacts" / "step7"
SEED = 600


def valid(data, n):
    if data.shape != (n, 1024) or not torch.isfinite(data).all() or (data.norm(dim=1) < 1e-8).any():
        raise ValueError("Invalid crop features. Check the cache or encoder.")
    return data


def from_blob(blob, n):
    if not isinstance(blob, bytes) or len(blob) != n * 4096:
        raise ValueError("Incomplete crop in cache.")
    return valid(torch.from_numpy(np.frombuffer(blob, dtype="<f4").copy().reshape(n, 1024)), n)


def previous_center(db, ident, size):
    if db is None:
        return None
    row = db.execute(
        "SELECT info,pair FROM crops WHERE version=? AND id=?", (OBJECT_VERSION, ident)
    ).fetchone()
    if not row or row[1] is None:
        return None
    crops = json.loads(row[0])["crops"]
    if not crops or tuple(crops[0]) != boxes(size)[0]:
        return None
    return from_blob(row[1], 2)[:1]


@torch.inference_mode()
def scan(rows, db, old, archive, encoder, source):
    db.execute(
        "CREATE TABLE IF NOT EXISTS views(source TEXT, id INTEGER, vec BLOB, digest BLOB, PRIMARY KEY(source,id))"
    )
    start = time.monotonic()
    results = []
    reused = new = cached = 0
    for i, row in enumerate(rows, 1):
        key = (source, row[0])
        hit = db.execute("SELECT vec,digest FROM views WHERE source=? AND id=?", key).fetchone()
        if hit:
            blob, digest = hit
            if sha256(blob).digest() != digest:
                raise ValueError(
                    f"Damaged Step 8 cache for image {row[0]}. Move the Step 8 SQLite file aside."
                )
            vectors = from_blob(blob, 3)
            cached += 1
        else:
            with read_image(archive, row[1]) as image:
                center = previous_center(old, row[0], image.size)
                batch = pixels(image, center is not None)
            vectors = valid(encoder.encode(batch).cpu().float(), len(batch))
            if center is not None:
                vectors = torch.cat([center, vectors])
                reused += 1
            new += len(batch)
            blob = vectors.numpy().astype("<f4", copy=False).tobytes()
            with db:
                db.execute(
                    "INSERT INTO views VALUES (?,?,?,?)", (*key, blob, sha256(blob).digest())
                )
        results.append(vectors)
        if i == 1 or i % 32 == 0 or i == len(rows):
            print(
                f"Photos {i:,}/{len(rows):,} | new views {new:,} | Step 7 centers {reused:,} | "
                f"Step 8 cache hits {cached:,} | {time.monotonic() - start:.1f} s",
                flush=True,
            )
    return torch.stack(results)


def verify_previous(report, rows):
    if report and [r["id"] for r in report["records"]] != [str(row[0]) for row in rows]:
        raise ValueError("Step 7 sample IDs differ. Check the run and sample size.")


def score(output, rows, previous=None):
    verify_previous(previous, rows)
    truth = torch.tensor([r[2:4] for r in rows], dtype=torch.float64)
    errors = {k: haversine_km(v, truth).numpy() for k, v in output.items()}
    summary = {k: metrics(v) for k, v in errors.items()}
    if previous:
        # Reconstruct the old, detector-gated center control using the same 135 eligible images
        # on the initial 512-photo pilot (other sample sizes can have different counts).
        mask = np.array([bool(r["crops"]) for r in previous["records"]])
        old = metrics(np.where(mask, errors["center_zoom"], errors["consensus"]))
        for name, m in (
            ("baseline", summary["baseline"]),
            ("consensus", summary["consensus"]),
            ("center_zoom", old),
        ):
            if abs(m["geoscore"] - previous["metrics"][name]["geoscore"]) > 0.005:
                raise ValueError(f"Step 7 {name} score differs. Check the run and crop cache.")
        print(
            f"Step 7 reproduced | original, consensus and gated center ({int(mask.sum())}/{len(rows)})"
        )
    for name, m in summary.items():
        print(
            f"{name:11} | GeoScore {m['geoscore']:.2f} | median {m['median_km']:.2f} km | "
            f"within 25 km {m['within_25km_pct']:.2f}% | within 200 km {m['within_200km_pct']:.2f}%"
        )
    contrasts = {}
    for k in METHODS:
        if k == "consensus":
            continue
        delta = paired(errors["consensus"], errors[k], [r[6] for r in rows])
        delta["moved"] = int((output[k] != output["consensus"]).any(1).sum())
        shifts = haversine_km(output["consensus"], output[k]).numpy()
        delta["shift_over_1km"] = int((shifts > 1).sum())
        contrasts[k] = delta
        lo, hi = delta["bootstrap_95_pct"]
        print(
            f"{k} vs consensus | GeoScore {delta['geoscore_delta']:+.2f} | paired 95% interval "
            f"[{lo:+.2f}, {hi:+.2f}] | {delta['shift_over_1km']:,} shifted >1 km | "
            f"within 25 km {delta['gained_25km']} gained, {delta['lost_25km']} lost"
        )
    records = [
        dict(
            id=str(r[0]),
            truth=list(r[2:4]),
            predictions={k: v[i].tolist() for k, v in output.items()},
            error_km={k: float(v[i]) for k, v in errors.items()},
        )
        for i, r in enumerate(rows)
    ]
    return dict(metrics=summary, paired=contrasts, records=records)


def example_indices(records):
    # Show both directions of the largest changes in distance, then original sample order.
    delta = [r["error_km"]["fusion"] - r["error_km"]["consensus"] for r in records]
    ranked = sorted(range(len(delta)), key=delta.__getitem__)
    gains = [i for i in ranked if delta[i] < -1][:8]
    losses = [i for i in reversed(ranked) if delta[i] > 1][:8]
    alternating = [i for j in range(8) for group in (gains, losses) for i in group[j : j + 1]]
    return list(dict.fromkeys(alternating + list(range(len(delta)))))[:20]


def render(path, rows, report, label):
    examples = []
    with zipfile.ZipFile(RAW / holdout.ARCHIVE) as archive:
        for i in example_indices(report["records"]):
            with read_image(archive, rows[i][1]) as image:
                examples.append(example(image, report["records"][i]))
    gallery(path, examples, label, report)


def sample_order(rows, limit, remainder=False):
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    if remainder:
        excluded = {rows[i][6] for i in order[:512]}
        order = [i for i in order[512:] if rows[i][6] not in excluded]
        if not order:
            raise ValueError("No camera sequences remain after excluding the pilot.")
    return order[:limit] if limit else order


def evaluate(run, limit, cpu, remainder=False):
    print("Checking Test 04, the archive split and the original feature cache ...", flush=True)
    rows, features, ref = test_data(run, selection("archive")[0])
    order = sample_order(rows, limit, remainder)
    if remainder:
        print("Excluded all camera sequences in the 512-image pilot.", flush=True)
    subset = [rows[i] for i in order]
    mode = "cpu" if cpu else "accelerated"
    name = f"sample-{len(subset)}" + ("-cpu" if cpu else "")
    if remainder:
        name = "remainder-" + name
    folder = DEST / run / name
    folder.mkdir(parents=True, exist_ok=True)
    prev = PREV / run / name / "report.json"
    old = json.loads(prev.read_text(encoding="utf-8")) if prev.exists() else None
    if old and (
        old["run"] != run
        or old["source"] != ref["sample_fingerprint"]
        or old["version"] != OBJECT_VERSION
    ):
        raise ValueError("Step 7 inputs changed. Check the earlier report.")
    verify_previous(old, subset)
    base = get_model()
    if cpu:
        context, label = nullcontext(base), "PyTorch CPU"
    else:
        from scripts.accelerate import selected, cache_key
        from ml.training.accelerated import AcceleratedEncoder

        profile = selected()
        if not profile or cache_key(profile) != run:
            raise ValueError("Use --cpu or the qualified encoder for this run.")
        context, label = AcceleratedEncoder(profile, trial), profile["label"]
    print(f"New views using {label}. Reading prior caches without changing them.", flush=True)
    path = PREV / run / f"test04-{mode}.sqlite3"
    reader = closing(connect(path, readonly=True)) if path.is_file() else nullcontext(None)
    source = "|".join([VERSION, CACHE_VERSION, run, mode, ref["sample_fingerprint"]])
    with (
        closing(sqlite3.connect(folder.parent / f"views-{mode}.sqlite3")) as db,
        reader as prior,
        zipfile.ZipFile(RAW / holdout.ARCHIVE) as archive,
        context as encoder,
    ):
        crops = scan(subset, db, prior, archive, encoder, source)
    out = predict(base, features[order], crops)
    report = score(out, subset, old)
    report.update(
        run=run,
        version=VERSION,
        encoder=label,
        images=len(subset),
        seed=SEED,
        remainder=remainder,
        source=ref["sample_fingerprint"],
        vote_weight=VOTE_WEIGHT,
        fusion_weight=FUSION_WEIGHT,
    )
    save(folder / "report.json", report)
    render(folder / "gallery.html", subset, report, label)
    print(f"Report: {folder / 'report.json'}\nGallery: {folder / 'gallery.html'}")


@torch.inference_mode()
def photo(path):
    with Image.open(path, formats=("JPEG", "PNG", "WEBP")) as raw:
        if (
            raw.width * raw.height > 40_000_000
            or min(raw.size) < 32
            or max(raw.size) > 20 * min(raw.size)
        ):
            raise ValueError(
                "Use 32 pixels or more per side, up to 40 MP and a maximum aspect ratio of 20:1."
            )
        im = ImageOps.exif_transpose(raw).convert("RGB")
    base = get_model()
    vectors = base.encode(torch.cat([transform(im)[None], pixels(im)]))
    out = predict(base, vectors[:1], vectors[None, 1:])
    result = dict(id="Your photo", predictions={k: v[0].tolist() for k, v in out.items()})
    for name, (lat, lon) in result["predictions"].items():
        print(f"{name:11} | {lat:.5f}, {lon:.5f}")
    save(DEST / "photo.json", result)
    gallery(DEST / "photo.html", [example(im, result)], "PyTorch CPU")
    print(f"Preview: {DEST / 'photo.html'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    single = commands.add_parser("photo")
    single.add_argument("--image", required=True, type=Path)
    test = commands.add_parser("evaluate")
    test.add_argument("--run", required=True)
    test.add_argument("--limit", default=512, type=int, help="Use 0 for the full Test 04 archive.")
    test.add_argument(
        "--remainder",
        action="store_true",
        help="Exclude all camera sequences of the first 512 photos.",
    )
    test.add_argument("--cpu", action="store_true", help="Compute new views with PyTorch CPU.")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    DEST.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(DEST / "views.lock", timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        if args.action == "photo":
            photo(args.image)
        else:
            if not re.fullmatch("[0-9a-f]{20}", args.run) or args.limit < 0:
                parser.error("Use your accelerated run ID and a nonnegative limit.")
            evaluate(args.run, args.limit, args.cpu, args.remainder)
    print("Website and model weights unchanged.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Repeat the command to reuse completed images.")
    except (OSError, RuntimeError, KeyError, ValueError, sqlite3.Error) as exc:
        raise SystemExit(f"Multi-view evaluation stopped. {exc}") from exc
