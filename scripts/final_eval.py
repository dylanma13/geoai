"""Step 14. Fixed, sequence-disjoint OSV-5M Test 00 evaluation for GeoAI."""

import argparse
from collections import Counter
from contextlib import closing, nullcontext
import csv
import hashlib
from http.client import IncompleteRead
import json
from pathlib import PurePosixPath
import re
import sqlite3
import time
import zipfile

import numpy as np
import torch

from ml.inference import engine
from ml.inference.osv5m import get_model, transform
from ml.inference.weights import DIGEST
from ml.retrieval import hypotheses
from ml.training import catalog, download, holdout, scale
from ml.training.accelerated import AcceleratedEncoder
from ml.training.dataset import read_image
from ml.training.features import CACHE_VERSION
from ml.training.finetune import haversine_km
from ml.views import pixels, FUSION_WEIGHT
from scripts import accelerate, refine
from scripts.benchmark import save, trial
from scripts.demo_runtime import digest
from scripts.evaluate import metrics, paired
from ml import final_report

ARCHIVE = "images/test/00.zip"
SIZE = 2251257459
SHA = "a04c58c2b79efe74b44b8e4d452cee863794607628c87c44fae26eb4e72bab2a"
N = 4096
DEST = catalog.ROOT / "artifacts" / "step14" / "test00"
METHODS = ("single", "original", "tuned")
VERSION = "test00-sequence-v1"


def archive():
    if catalog.REVISION != "cff33609b56b54d8743b7ee7a416eb8433e9a681":
        raise ValueError("Dataset revision mismatch.")
    path = catalog.RAW / ARCHIVE
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = download.part_path(path)
        print(
            f"Downloading Test 00 ({SIZE / 1e9:.2f} GB). Existing training archives stay unchanged.",
            flush=True,
        )
        for attempt in range(4):
            try:
                download.transfer(download.BASE + ARCHIVE, part, SIZE)
                break
            except (OSError, IncompleteRead):
                if attempt == 3:
                    raise
                time.sleep(2 ** (attempt + 1))
    else:
        part = path
    print("Verifying Test 00 ...", flush=True)
    if part.stat().st_size != SIZE or digest(part) != SHA:
        raise ValueError(f"Test 00 verification failed. Move {part} aside before restarting.")
    if part != path:
        part.replace(path)
    return path


def checkpoint():
    if not engine.EXPORT.is_file():
        raise ValueError("Step 11 verified.pt is missing in the original GeoAI project.")
    state = torch.load(engine.EXPORT, map_location="cpu", weights_only=True)
    cfg = state["config"]
    run, mode = cfg["run"], cfg["mode"]
    if (
        state.get("format") != 1
        or state.get("verified_rows") != refine.previous.SAMPLE
        or cfg["encoder"] != CACHE_VERSION
        or not re.fullmatch("[a-f0-9]{20}", run)
        or mode not in ("cpu", "accelerated")
    ):
        raise ValueError("Unexpected Step 11 checkpoint or encoder.")
    folder = refine.DEST / run / mode
    saved = torch.load(folder / "candidate.pt", map_location="cpu", weights_only=True)
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if (
        report["config"] != cfg
        or report["validation"]["chosen"] != state["epoch"]
        or saved["config"] != cfg
        or saved["epoch"] != state["epoch"]
        or saved["weights"].keys() != state["weights"].keys()
        or not all(torch.equal(v, saved["weights"][k]) for k, v in state["weights"].items())
    ):
        raise ValueError("Step 10 and Step 11 disagree. Check the project before evaluation.")
    return state


def exclusions(cfg):
    print("Checking the five training partitions and excluding Test 04 ...", flush=True)
    for name, (size, sha) in holdout.FILES.items():
        path = catalog.RAW / name
        if not path.is_file() or path.stat().st_size != size or digest(path) != sha:
            raise ValueError(f"Missing or altered earlier test data: {path}")
    prev = refine.load_report(cfg["run"], cfg["mode"])
    blocked = scale.exclusions()
    ids, seqs, hashes = set(), set(), set(blocked.digests)
    with closing(catalog.connect(catalog.DB, readonly=True)) as db:
        db.execute("BEGIN")
        total = 0
        for shard in prev["bank"]["archives"]:
            i = shard["archive"]
            rows, _ = refine.previous.catalog_rows(db, i, blocked)
            if (
                scale.identity(cfg["run"], i, rows) != shard["identity"]
                or len(rows) != shard["references"]
            ):
                raise ValueError(f"Catalog differs from Step 9 for training ZIP {i:02}.")
            total += len(rows)
        if total != cfg["training"]:
            raise ValueError("Step 10 training count changed.")
        for ident, seq, blob in db.execute(
            "SELECT s.id,l.seq,s.digest FROM samples s JOIN labels l "
            "USING(id) WHERE s.shard BETWEEN 0 AND 4"
        ):
            ids.add(ident)
            seqs.add(seq)
            hashes.add(blob)
    with zipfile.ZipFile(catalog.RAW / holdout.ARCHIVE) as z:
        old = {int(PurePosixPath(i.filename).stem) for i in z.infolist() if not i.is_dir()}
    matched = set()
    for ident, _, _, _, seq, *_ in catalog.read_metadata(catalog.RAW / "test.csv", {"invalid": 0}):
        if ident in old:
            seqs.add(seq)
            matched.add(ident)
    if old != matched:
        raise ValueError("Incomplete Test 04 sequence information.")
    ids.update(old)
    print(
        f"Confirmed {total:,} training photos. Excluding all catalog samples and {len(old):,} Test 04 IDs."
    )
    return ids, seqs, hashes


def draw(rows, count):
    # Two fixed, label-independent ordering keys avoid favoring long sequences.
    def key(kind, value):
        return hashlib.sha256(f"{VERSION}/{kind}/{value}".encode()).digest()

    groups = {}
    for row in rows:
        seq = row[6]
        if seq not in groups or key("photo", row[0]) < key("photo", groups[seq][0]):
            groups[seq] = row
    if len(groups) < count:
        raise ValueError("Insufficient eligible sequences for the fixed evaluation.")
    return [
        groups[seq] for seq in sorted(groups, key=lambda seq: key("sequence", seq))[:count]
    ], len(groups)


def signature(rows, state, profile):
    return dict(
        version=VERSION,
        sample=hashlib.sha256(repr(rows).encode()).hexdigest(),
        checkpoint=digest(engine.EXPORT),
        original=DIGEST,
        epoch=state["epoch"],
        training=state["config"]["training"],
        run=state["config"]["run"],
        encoder=CACHE_VERSION,
        device=profile,
        torch=str(torch.__version__),
        archive=ARCHIVE,
        archive_sha256=SHA,
        revision=catalog.REVISION,
        fusion=FUSION_WEIGHT,
    )


@torch.inference_mode()
def predict(base, tuned, encoder, image):
    # Match Studio's four-view input. No metadata enters this function.
    views = torch.cat([transform(image)[None], pixels(image)])
    x = encoder.encode(views).cpu().float()
    if x.shape != (4, 1024) or not torch.isfinite(x).all():
        raise ValueError("Invalid visual features.")
    fused = (1 - FUSION_WEIGHT) * x[:1] + FUSION_WEIGHT * x[1:].mean(0, keepdim=True)
    single = hypotheses(base, x[:1])[0][0, 0]
    points = torch.stack((single, engine.rank(base, fused)[0][0], engine.rank(tuned, fused)[0][0]))
    return points.double().numpy()


def valid(points):
    if (
        points.shape != (3, 2)
        or not np.isfinite(points).all()
        or (np.abs(points) > [90, 180]).any()
    ):
        raise ValueError("Invalid prediction in Step 14.")
    return points


def scan(folder, rows, source, base, tuned, encoder, config):
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    with closing(sqlite3.connect(folder / "progress.sqlite3")) as db, zipfile.ZipFile(source) as z:
        db.execute(
            "CREATE TABLE IF NOT EXISTS predictions(id INTEGER PRIMARY KEY, points BLOB, checksum TEXT)"
        )

        def checksum(ident, blob):
            return hashlib.sha256(f"{key}/{ident}".encode() + blob).hexdigest()

        results = {}
        for ident, blob, sha in db.execute("SELECT id,points,checksum FROM predictions"):
            if checksum(ident, blob) != sha:
                raise ValueError("Damaged or incompatible Step 14 progress file.")
            results[ident] = valid(np.frombuffer(blob, dtype="<f8").reshape(3, 2))
        if not results.keys() <= {r[0] for r in rows}:
            raise ValueError("Unexpected photo IDs in cache.")
        print(f"Cached {len(results):,}/{len(rows):,} | 4 views per new photo", flush=True)
        start = time.monotonic()
        added = 0
        for row in rows:
            ident = row[0]
            if ident in results:
                continue
            with read_image(z, row[1]) as image:
                points = valid(predict(base, tuned, encoder, image))
            blob = points.astype("<f8", copy=False).tobytes()
            db.execute(
                "INSERT INTO predictions VALUES (?,?,?)", (ident, blob, checksum(ident, blob))
            )
            results[ident] = points
            added += 1
            if added % 8 == 0 or added == 1 or len(results) == len(rows):
                db.commit()
            if added == 1 or added % 64 == 0 or len(results) == len(rows):
                elapsed = time.monotonic() - start
                left = elapsed * (len(rows) - len(results)) / added / 60
                print(
                    f"{len(results):,}/{len(rows):,} | {added / max(0.001, elapsed):.2f} photos/s | "
                    f"about {left:.1f} min left",
                    flush=True,
                )
    return np.stack([results[r[0]] for r in rows])


def summarize(rows, points):
    if len(rows) != len(set(r[6] for r in rows)) or len(rows) != len(points):
        raise ValueError("Expected one prediction per distinct sequence.")
    truth = torch.tensor([r[2:4] for r in rows], dtype=torch.float64)
    errors = {
        name: haversine_km(torch.from_numpy(points[:, i]), truth).numpy()
        for i, name in enumerate(METHODS)
    }
    summary = {k: metrics(v) for k, v in errors.items()}
    comparisons = {
        k: paired(errors[ref], errors[method], [r[6] for r in rows])
        for k, ref, method in (("tuning", "original", "tuned"), ("views", "single", "original"))
    }
    return summary, comparisons, errors


def write(folder, rows, points, plan):
    summary, tests, errors = summarize(rows, points)
    report = dict(plan, metrics=summary, comparisons=tests)
    for name, m in summary.items():
        refine.describe(name, m)
    for name, t in tests.items():
        lo, hi = t["bootstrap_95_pct"]
        print(
            f"{name} | GeoScore {t['geoscore_delta']:+.2f} | paired 95% interval [{lo:+.2f}, {hi:+.2f}]"
        )
    temp = folder / "predictions.tmp"
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["id", "true_lat", "true_lon"]
            + [k + "_" + v for k in METHODS for v in ("lat", "lon", "km")]
        )
        for j, r in enumerate(rows):
            writer.writerow(
                [r[0], *r[2:4]]
                + [val for i, k in enumerate(METHODS) for val in (*points[j, i], errors[k][j])]
            )
    temp.replace(folder / "predictions.csv")
    save(folder / "report.json", report)
    final_report.write(folder, report, errors)
    print(f"Report: {folder / 'results.html'}\nPortfolio copy: {folder / 'portfolio.md'}")
    print("Evaluation complete. Original and tuned weights unchanged.")


def run(action, accelerated):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    state = checkpoint()
    cfg = state["config"]
    profile = accelerate.selected() if accelerated else None
    if accelerated and (not profile or accelerate.cache_key(profile) != cfg["run"]):
        raise ValueError(
            "No matching qualified encoder. Use the CPU option by omitting --accelerated."
        )
    label = profile["label"] if profile else "PyTorch CPU"
    print(f"Verified epoch {state['epoch']} | {label} | Test 00 | target {N:,} distinct sequences")
    banned = exclusions(cfg)
    base = get_model()
    tuned = engine.tuned_model(base, state)
    if action == "check":
        with zipfile.ZipFile(catalog.RAW / holdout.ARCHIVE) as z:
            first = next(i for i in z.infolist() if not i.is_dir())
            with read_image(z, first.filename) as image:
                valid(predict(base, tuned, base, image))
        print("Step 14 check passed on an earlier Test 04 image. No final sample opened.")
        return
    source = archive()
    print(
        "Screening Test 00 for shared photos, camera sequences and duplicate image bytes ...",
        flush=True,
    )
    pool, reasons = holdout.select_rows(catalog.RAW / "test.csv", source, banned)
    rows, nseq = draw(pool, N)
    codes = Counter(r[5] for r in rows if r[5])
    config = signature(rows, state, profile)
    plan = dict(
        config=config,
        images=len(rows),
        sequences=len(rows),
        countries=len(codes),
        eligible_images=len(pool),
        eligible_sequences=nseq,
        excluded=reasons,
        device=label,
    )
    folder = DEST / cfg["run"] / ("accelerated" if profile else "cpu")
    folder.mkdir(parents=True, exist_ok=True)
    print(
        f"{len(pool):,} eligible images | {nseq:,} sequences | "
        f"{N:,} selected | {len(codes)} country and territory codes"
    )
    with closing(sqlite3.connect(folder / "run.lock", timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        filename = folder / "plan.json"
        if filename.exists() and json.loads(filename.read_text(encoding="utf-8")) != plan:
            raise ValueError(
                "Sample, environment or verified weights changed. Preserve your prior results."
            )
        save(filename, plan)
        with AcceleratedEncoder(profile, trial) if profile else nullcontext(base) as encoder:
            points = scan(folder, rows, source, base, tuned, encoder, config)
        write(folder, rows, points, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "run"])
    parser.add_argument(
        "--accelerated", action="store_true", help="Use the previously qualified OpenVINO encoder"
    )
    args = parser.parse_args()
    run(args.action, args.accelerated)


if __name__ == "__main__":
    main()
