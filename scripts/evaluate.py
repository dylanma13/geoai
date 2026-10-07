"""Compare a completed archive checkpoint against the original on OSV-5M test ZIP 04."""

import argparse
import csv
import hashlib
import json
import re
import sqlite3
import time
import zipfile
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from ml.inference.osv5m import get_model
from ml.inference.weights import ModelError
from ml.training import holdout
from ml.training.accelerated import AcceleratedEncoder
from ml.training.features import (
    RUNS,
    CACHE_VERSION,
    cache_features,
    fingerprint,
    load_split,
    selection,
)
from ml.training.finetune import Heads, decode, gather, haversine_km
from scripts.accelerate import selected, cache_key
from scripts.benchmark import save, trial

OUT = RUNS / "evaluation" / "test04"
RADII = (1, 25, 200, 750, 2500)


def checkpoint(run, data):
    if run == "cpu":
        folder = RUNS / "archive"
    elif re.fullmatch("[a-f0-9]{20}", run):
        folder = RUNS / "acceleration" / run / "archive"
    else:
        raise ValueError("Use the 20-character archive run ID or cpu.")
    path = folder / "best.pt"
    if not path.is_file():
        raise ValueError(f"No winning checkpoint at {path}. Check the archive run ID.")
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["config"]
    profile = cfg.get("acceleration")
    expected = cache_key(profile) if profile else "cpu"
    if (
        run != expected
        or cfg["preset"] != "archive"
        or cfg["data"] != data
        or cfg != report["config"]
        or report["best_source"] != "candidate"
        or len(report["epochs"]) != cfg["epochs"]
        or not 0 < state["epoch"] == report["best_epoch"] <= cfg["epochs"]
    ):
        raise ValueError("Checkpoint, training report and current archive split do not agree.")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return state, digest


@torch.inference_mode()
def predict(base, heads, x):
    # No ground-truth labels, country names or coordinates enter the two predictors.
    locations = []
    for batch in x.split(64):
        logits, raw = heads(batch)
        if not torch.isfinite(logits).all() or not torch.isfinite(raw).all():
            raise ValueError("Invalid model output.")
        ids = logits.argmax(dim=1)
        locations.append(decode(base, ids, gather(raw, ids)))
    result = torch.cat(locations)
    if not torch.isfinite(result).all():
        raise ValueError("Invalid GPS predictions.")
    return result


def scores(km):
    return 5000 * np.exp(-km / 1492.7)


def metrics(km):
    return dict(
        geoscore=float(scores(km).mean()),
        median_km=float(np.median(km)),
        mean_km=float(km.mean()),
        p90_km=float(np.percentile(km, 90)),
        **{f"within_{k}km_pct": float(100 * (km <= k).mean()) for k in RADII},
    )


def paired(before, after, sequences):
    """Resample complete camera sequences, keeping each pair of predictions together."""
    if len(before) != len(after) or len(before) != len(sequences) or not len(before):
        raise ValueError("Paired metrics require matching, nonempty samples.")
    if not (np.isfinite(before).all() and np.isfinite(after).all()):
        raise ValueError("Non-finite distance.")
    delta = scores(after) - scores(before)
    _, index = np.unique(sequences, return_inverse=True)
    sizes = np.bincount(index)
    totals = np.bincount(index, weights=delta)
    rng = np.random.default_rng(47)
    samples = []
    for _ in range(40):
        pick = rng.integers(0, len(sizes), size=(50, len(sizes)))
        samples.extend(totals[pick].sum(axis=1) / sizes[pick].sum(axis=1))
    return dict(
        geoscore_delta=float(delta.mean()),
        sequences=len(sizes),
        bootstrap_95_pct=np.percentile(samples, [2.5, 97.5]).tolist(),
        median_delta_km=float(np.median(after) - np.median(before)),
        within_25km_delta_pp=float(100 * ((after <= 25).mean() - (before <= 25).mean())),
        gained_25km=int(((before > 25) & (after <= 25)).sum()),
        lost_25km=int(((before <= 25) & (after > 25)).sum()),
    )


def write_predictions(folder, rows, a, b, old, new):
    temp = folder / "predictions.tmp"
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "image_id",
                "true_lat",
                "true_lon",
                "baseline_lat",
                "baseline_lon",
                "candidate_lat",
                "candidate_lon",
                "baseline_km",
                "candidate_km",
            ]
        )
        for row, p, q, d, e in zip(rows, a.tolist(), b.tolist(), old, new, strict=True):
            writer.writerow([row[0], row[2], row[3], *p, *q, float(d), float(e)])
    temp.replace(folder / "predictions.csv")


def evaluate(run, smoke=False, cpu=False):
    state, digest = checkpoint(run, fingerprint(selection("archive")))
    profile = state["config"].get("acceleration")
    if cpu:
        profile = None
    if profile and selected() != profile:
        raise ValueError(
            "The qualified device changed. Add --cpu to evaluate both models on PyTorch."
        )
    backend = profile["label"] if profile else "PyTorch CPU"
    key = cache_key(profile) if profile else "cpu-" + CACHE_VERSION[:16]
    base = get_model().eval().requires_grad_(False)
    heads = Heads(base).eval()
    original = heads.snapshot()
    heads.restore(state["weights"])
    if all(torch.equal(param, state["weights"][name]) for name, param in original.items()):
        raise ValueError("Candidate is identical to baseline.")
    heads.restore(original)
    print(f"Original vs. archive epoch {state['epoch']} | {backend} | OSV-5M test 04", flush=True)
    training = holdout.training_keys()
    metadata = holdout.fetch("test.csv")
    photos = holdout.fetch(holdout.ARCHIVE)
    rows, excluded = holdout.select_rows(metadata, photos, training)
    print(f"Eligible: {len(rows):,} | exclusions: {excluded}", flush=True)
    if smoke:
        rows = rows[:16]
    if len(rows) < 2:
        raise ValueError("Test sample too small.")
    cache = OUT / f"features-{key}.sqlite3"
    if profile:
        with AcceleratedEncoder(profile, trial) as encoder:
            cache_features(
                encoder,
                [rows],
                chunk=16,
                cache=cache,
                prepare=encoder.prepare,
                source_archive=photos,
            )
    else:
        cache_features(base, [rows], cache=cache, source_archive=photos)
    data = load_split(rows, cache=cache)
    a = predict(base, heads, data.features)
    heads.restore(state["weights"])
    b = predict(base, heads, data.features)
    before = haversine_km(a, data.gps).numpy()
    after = haversine_km(b, data.gps).numpy()
    if smoke:
        print(
            f"Evaluation smoke passed on {len(rows)} photos. Run again without --smoke for metrics."
        )
        return
    difference = paired(before, after, [row[6] for row in rows])
    report = dict(
        run=run,
        epoch=state["epoch"],
        checkpoint_sha256=digest,
        backend=backend,
        cache_key=key,
        test_archive=holdout.ARCHIVE,
        revision=holdout.REVISION,
        images=len(rows),
        exclusions=excluded,
        sample_fingerprint=fingerprint([rows]),
        baseline=metrics(before),
        candidate=metrics(after),
        paired=difference,
    )
    folder = OUT / run / key / digest[:16]
    folder.mkdir(exist_ok=True, parents=True)
    write_predictions(folder, rows, a, b, before, after)
    save(folder / "report.json", report)
    print(f"Test 04 | {len(rows):,} photos | {difference['sequences']:,} sequences")
    for label in ("baseline", "candidate"):
        m = report[label]
        print(
            f"{label.capitalize():10} | GeoScore {m['geoscore']:.2f} | median {m['median_km']:.2f} km "
            f"| within 25 km {m['within_25km_pct']:.2f}% | within 200 km {m['within_200km_pct']:.2f}%"
        )
    low, high = difference["bootstrap_95_pct"]
    print(
        f"GeoScore change {difference['geoscore_delta']:+.2f} | paired 95% interval [{low:+.2f}, {high:+.2f}]"
    )
    print(f"Within 25 km: {difference['gained_25km']} gained, {difference['lost_25km']} lost.")
    print(f"Report: {folder / 'report.json'}")
    print(f"Per-photo results: {folder / 'predictions.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", required=True, help="Archive profile ID from its report path, or cpu."
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Check the first 16 eligible images without scoring."
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Use PyTorch for both models even for a GPU-trained candidate.",
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with closing(sqlite3.connect(RUNS / "training.lock", timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        evaluate(args.run, args.smoke, args.cpu)
    print(
        f"Evaluation complete in {time.perf_counter() - started:.1f} s. Website weights unchanged."
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Rerun the same command to resume feature extraction.")
    except (
        ValueError,
        RuntimeError,
        OSError,
        KeyError,
        sqlite3.Error,
        zipfile.BadZipFile,
        ModelError,
    ) as exc:
        raise SystemExit(f"Evaluation stopped. {exc}") from exc
