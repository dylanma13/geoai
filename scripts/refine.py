"""Step 10. Reuse five reference archives to fine-tune and evaluate the location heads."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import time
import zipfile

from PIL import Image, ImageOps
import torch

from ml.inference.osv5m import get_model, transform
from ml.training import refine, scale
from ml.training.catalog import ROOT, DB, RAW, connect, CELLS
from ml.training.features import Split, CACHE_VERSION
from ml.training.finetune import Heads, haversine_km
from ml.training.holdout import ARCHIVE
from ml.tuning_gallery import gallery, preview
from ml.views import FUSION_WEIGHT, pixels
from scripts import scale as previous
from scripts.evaluate import metrics, paired
from scripts.train import atomic_save

DEST = ROOT / "artifacts" / "step10"
SHARDS = 5


def load_report(run, mode):
    path = previous.DEST / run / mode / f"shards-{SHARDS:02}" / "report.json"
    if not path.is_file():
        raise ValueError(f"Need the completed Step 9 five-archive report at {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if (
        report["run"] != run
        or report["mode"] != mode
        or report["shards"] != SHARDS
        or report["images"] != previous.SAMPLE
        or report["version"] != 1
        or [r["archive"] for r in report["bank"]["archives"]] != list(range(SHARDS))
    ):
        raise ValueError("Step 9 run, archive count or sample mismatch.")
    return report


def validation_rows(db, banned):
    rows = db.execute("""SELECT s.id,s.member,l.lat,l.lon,l.seq,s.digest,l.country,l.cell
                       FROM samples s JOIN labels l USING(id)
                       WHERE s.shard=0 AND s.val=1 AND l.val=1 ORDER BY s.ordinal""").fetchall()
    result = [
        r
        for r in rows
        if r[0] not in banned.ids and r[4] not in banned.sequences and r[5] not in banned.digests
    ]
    if not result:
        raise ValueError("Empty validation set.")
    return result


def check_rows(rows, ids, sequences, digests):
    if any(r[0] in ids or r[4] in sequences or r[5] in digests for r in rows):
        raise ValueError("Validation leakage in training rows.")
    if any(not 0 <= r[7] < CELLS for r in rows):
        raise ValueError("Invalid cell ID.")


def data(run, mode, report, banned):
    archives = report["bank"]["archives"]
    count = sum(a["references"] for a in archives)
    if count <= 0 or count > SHARDS * 50000:
        raise ValueError("Invalid reference count.")
    x = torch.empty(count, 1024)
    labels = torch.empty(count, dtype=torch.long)
    gps = torch.empty(count, 2, dtype=torch.float64)
    pos = 0
    digest = sha256()
    with closing(connect(DB, readonly=True)) as db:
        db.execute("BEGIN")
        val = validation_rows(db, banned)
        holdout = ({r[0] for r in val}, {r[4] for r in val}, {r[5] for r in val})
        check_rows(val, set(), set(), set())
        val_x = previous.matrix(run, mode, 0, val)
        validation = Split(
            val_x,
            torch.tensor([r[7] for r in val]),
            torch.tensor([r[2:4] for r in val], dtype=torch.float64),
        )
        digest.update(scale.identity(run, 0, val).encode())
        digest.update(memoryview(val_x.numpy()))
        for a in archives:
            i = a["archive"]
            rows, _ = previous.catalog_rows(db, i, banned)
            check_rows(rows, *holdout)
            if len(rows) != a["references"] or scale.identity(run, i, rows) != a["identity"]:
                raise ValueError(
                    f"Archive {i:02} differs from Step 9. Check the catalog and encoder."
                )
            block = previous.matrix(run, mode, i, rows)
            digest.update(a["identity"].encode())
            digest.update(memoryview(block.numpy()))
            end = pos + len(rows)
            x[pos:end] = block
            gps[pos:end] = torch.tensor([r[2:4] for r in rows], dtype=torch.float64)
            labels[pos:end] = torch.tensor([r[7] for r in rows])
            print(f"Archive {i:02} | verified {len(rows):,} labeled vectors", flush=True)
            pos = end
            del block, rows
    print(f"Training {pos:,} | validation {len(val):,} | no image encoding", flush=True)
    config = dict(
        run=run,
        mode=mode,
        recipe=refine.RECIPE,
        encoder=CACHE_VERSION,
        features=digest.hexdigest(),
        training=pos,
        validation=len(val),
    )
    return Split(x, labels, gps), validation, config


def verify_step9(report, rows, reference, baseline):
    if report["source"] != reference["source"] or [r["id"] for r in report["records"]] != [
        str(r[0]) for r in rows
    ]:
        raise ValueError("Step 9 and Step 8 samples differ.")
    old = torch.tensor([r["predictions"]["fusion"] for r in report["records"]], dtype=torch.float64)
    if not torch.isfinite(old).all() or haversine_km(baseline, old).max() > 0.01:
        raise ValueError("Unable to reproduce Step 9 fusion.")


def describe(name, m):
    print(
        f"{name:12} | GeoScore {m['geoscore']:.2f} | median {m['median_km']:.2f} km | "
        f"within 25 km {m['within_25km_pct']:.2f}% | within 200 km {m['within_200km_pct']:.2f}%"
    )


def assess(folder, config, history, rows, gps, original, candidate):
    before = haversine_km(original, gps).numpy()
    after = haversine_km(candidate, gps).numpy()
    delta = paired(before, after, [r[6] for r in rows])
    scores = dict(fusion=metrics(before), tuned_fusion=metrics(after))
    for name, m in scores.items():
        describe(name, m)
    lo, hi = delta["bootstrap_95_pct"]
    print(
        f"Tuned vs original fusion | GeoScore {delta['geoscore_delta']:+.2f} | paired 95% interval "
        f"[{lo:+.2f}, {hi:+.2f}] | within 25 km {delta['gained_25km']} gained, {delta['lost_25km']} lost"
    )
    records = [
        dict(
            id=str(r[0]),
            truth=list(r[2:4]),
            original=original[i].tolist(),
            tuned=candidate[i].tolist(),
            original_km=float(before[i]),
            tuned_km=float(after[i]),
        )
        for i, r in enumerate(rows)
    ]
    report = dict(config=config, validation=history, metrics=scores, paired=delta, records=records)
    atomic_save(folder / "report.json", report)
    gallery(folder / "gallery.html", report, rows, RAW / ARCHIVE)
    print(f"Report: {folder / 'report.json'}\nGallery: {folder / 'gallery.html'}")


def experiment(action, run, mode, folder):
    report = load_report(run, mode)
    rows, _, fused, reference = previous.inputs(run, mode)
    base = get_model().eval()
    _, _, baseline, gps = previous.confirm(base, fused, rows, reference)
    verify_step9(report, rows, reference, baseline)
    banned = scale.exclusions()
    if any(r[0] not in banned.ids or r[6] not in banned.sequences for r in rows):
        raise ValueError("Missing test exclusions.")
    train, val, config = data(run, mode, report, banned)
    del banned
    if action == "check":
        print(f"One disposable update | loss {refine.smoke(base, train):.5f}")
        print("Step 10 check passed. No training checkpoint written.")
        return
    # No Test 04 rows, targets or scores are passed to fit.
    tuned, history = refine.fit(base, train, val, config, folder, metrics, atomic_save)
    del train, val
    candidate = refine.predict(tuned, fused)
    assess(folder, config, history, rows, gps, baseline, candidate)


@torch.inference_mode()
def photo(path, run, mode, folder):
    checkpoint = folder / "candidate.pt"
    if not checkpoint.exists():
        raise ValueError("Run train first to create the separate candidate checkpoint.")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    c = state["config"]
    if (
        c["run"] != run
        or c["mode"] != mode
        or c["encoder"] != CACHE_VERSION
        or c["recipe"] != refine.RECIPE
    ):
        raise ValueError("Candidate does not match this run and encoder.")
    with Image.open(path, formats=("JPEG", "PNG", "WEBP")) as src:
        if (
            src.width * src.height > 40_000_000
            or min(src.size) < 32
            or max(src.size) > 20 * min(src.size)
        ):
            raise ValueError(
                "Use a JPEG, PNG or WebP between 32 pixels per side and 40 MP, up to 20:1."
            )
        im = ImageOps.exif_transpose(src).convert("RGB")
    base = get_model()
    heads = Heads(base).eval()
    heads.restore(state["weights"])
    x = base.encode(torch.cat([transform(im)[None], pixels(im)]))
    blend = (1 - FUSION_WEIGHT) * x[:1] + FUSION_WEIGHT * x[1:].mean(0, keepdim=True)
    points = {
        name: refine.predict(model, blend)[0].tolist()
        for name, model in (("original", base), ("tuned", refine.predictor(base, heads)))
    }
    for name, point in points.items():
        print(f"{name:10} | {point[0]:.5f}, {point[1]:.5f}")
    atomic_save(folder / "photo.json", points)
    preview(folder / "photo.html", im, points)
    print(f"Local preview: {folder / 'photo.html'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "train", "photo"])
    parser.add_argument("--run", required=True, help="Step 9 archive run ID.")
    parser.add_argument(
        "--cpu", action="store_true", help="Read CPU-mode Step 9 caches. Both modes train on CPU."
    )
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{20}", args.run):
        parser.error("Use the 20-character ID from Step 9.")
    if (args.image is not None) != (args.action == "photo"):
        parser.error("Use --image only with photo, which requires it.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    mode = "cpu" if args.cpu else "accelerated"
    folder = DEST / args.run / mode
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with closing(sqlite3.connect(folder / "tuning.lock", timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        if args.action == "photo":
            photo(args.image, args.run, mode, folder)
        else:
            experiment(args.action, args.run, mode, folder)
    print(f"Finished in {time.monotonic() - start:.1f} s. Original weights and website unchanged.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Repeat train to resume from the last saved update.")
    except (OSError, ValueError, RuntimeError, KeyError, sqlite3.Error, zipfile.BadZipFile) as exc:
        raise SystemExit(f"Step 10 stopped. {exc}") from exc
