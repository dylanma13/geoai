"""Step 16. Compare the tuned geographic heads with and without Balanced scoring."""

import argparse
from contextlib import closing, nullcontext
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from zipfile import ZipFile

import numpy as np
import torch

from ml.inference import engine, balanced
from ml.inference.osv5m import get_model
from ml.inference.weights import DIGEST
from ml.training import catalog
from ml.training.dataset import read_image
from ml.training.features import CACHE_VERSION
from ml.training.finetune import haversine_km
from ml.training.accelerated import AcceleratedEncoder
from ml.views import VERSION
from scripts import accuracy, accelerate, final_eval, scale, multiview
from scripts.benchmark import save, trial
from scripts.demo_runtime import digest
from scripts.evaluate import metrics, paired

DEST = catalog.ROOT / "artifacts" / "step16"
NAMES = ("balanced", "combined", "original", "tuned")


@torch.inference_mode()
def predict(base, tuned, views):
    if tuned is None:
        raise ValueError("The verified Step 11 export is required for Balanced + Tuned.")
    out = accuracy.batch(base, views, tuned)
    out["combined"] = balanced.rank(tuned, views)[0]
    return {name: out[name] for name in NAMES}


def summarize(rows, points):
    """Camera-sequence bootstrap. Repeated sequences in the development set stay together."""
    if not rows or len({r[0] for r in rows}) != len(rows):
        raise ValueError("Need a nonempty sample of distinct photos.")
    seq = [r[6] for r in rows]
    truth = torch.tensor([r[2:4] for r in rows], dtype=torch.float64)
    values, errors = {}, {}
    for name in NAMES:
        v = torch.as_tensor(points[name], dtype=torch.float64)
        if (
            v.shape != truth.shape
            or not v.isfinite().all()
            or (v.abs() > v.new_tensor([90.0, 180.0])).any()
        ):
            raise ValueError(f"Bad coordinates from {name}")
        err = haversine_km(v, truth).numpy()
        errors[name] = err
        values[name] = dict(
            metrics(err),
            within_25km=int((err <= 25).sum()),
            within_200km=int((err <= 200).sum()),
            over_2500km=int((err > 2500).sum()),
        )
    changes = {}
    new = errors["combined"]
    for name in ("balanced", "tuned", "original"):
        ref = errors[name]
        changes["combined_vs_" + name] = dict(
            paired(ref, new, seq),
            over_2500km_change=int((new > 2500).sum() - (ref > 2500).sum()),
            large_misses_avoided=int(((new <= 2500) & (ref > 2500)).sum()),
            large_misses_added=int(((new > 2500) & (ref <= 2500)).sum()),
            p90_delta_km=float(np.percentile(new, 90) - np.percentile(ref, 90)),
        )
    return dict(
        metrics=values,
        comparisons=changes,
        n=len(rows),
        sequences=len(set(seq)),
        sample=accuracy.id_hash(rows),
        recipe=asdict(balanced.DEFAULT),
    ), errors


def write(folder, rows, points, settings):
    result, errors = summarize(rows, points)
    result["run"] = settings
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "predictions.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as out:
        w = csv.writer(out)
        w.writerow(
            ["photo_id", "true_lat", "true_lon"]
            + [k + "_" + f for k in NAMES for f in ("lat", "lon", "km")]
        )
        for i, r in enumerate(rows):
            w.writerow(
                [r[0], r[2], r[3]] + [v for k in NAMES for v in (*points[k][i], errors[k][i])]
            )
    tmp.replace(folder / "predictions.csv")
    save(folder / "report.json", result)
    print(
        f"{settings['sample_name']} | {len(rows):,} photos | {result['sequences']:,} camera sequences"
    )
    accuracy.show(result)
    print("Report saved to", folder / "report.json")
    print("Balanced remains the default. No weights changed.")
    return result


def cached(cfg, base):
    """Reconstruct the four views from Steps 4 and 8. No source JPEG is decoded."""
    run, mode = cfg["run"], cfg["mode"]
    rows, x, fused, ref = scale.inputs(run, mode)
    scale.confirm(base, fused, rows, ref)
    key = "|".join([VERSION, CACHE_VERSION, run, mode, ref["source"]])
    cache = multiview.DEST / run / f"views-{mode}.sqlite3"
    crop = []
    with closing(catalog.connect(cache, readonly=True)) as db:
        for r in rows:
            item = db.execute(
                "SELECT vec,digest FROM views WHERE source=? AND id=?", (key, r[0])
            ).fetchone()
            if not item or hashlib.sha256(item[0]).digest() != item[1]:
                raise ValueError(f"Missing or damaged crop for photo {r[0]}.")
            crop.append(multiview.from_blob(item[0], 3))
    return rows, torch.cat([x[:, None], torch.stack(crop)], dim=1)


def stamp(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def source_version():
    return dict(
        encoder=CACHE_VERSION,
        checkpoint=DIGEST,
        views=VERSION,
        geometry=digest(Path(accuracy.pixels.__code__.co_filename)),
        transform=digest(Path(accuracy.__file__)),
        torch=str(torch.__version__),
    )


@torch.inference_mode()
def scan(folder, archive, rows, encoder, key):
    """Cache the four frozen views, not just the pins, for future comparisons."""
    if not rows or len({r[0] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate sample.")
    seen = set()
    out = torch.empty(len(rows), 4, 1024)
    start = time.monotonic()
    with closing(sqlite3.connect(folder / "views.sqlite3")) as db, ZipFile(archive) as z:
        db.execute(
            "CREATE TABLE IF NOT EXISTS views (id INTEGER PRIMARY KEY, vec BLOB, checksum BLOB)"
        )
        lookup = {r[0]: i for i, r in enumerate(rows)}

        def checksum(ident, blob):
            return hashlib.sha256(f"{key}/{ident}/".encode() + blob).digest()

        for ident, blob, check in db.execute("SELECT id,vec,checksum FROM views"):
            if ident not in lookup or len(blob) != 16384 or checksum(ident, blob) != check:
                raise ValueError("Step 16 feature cache does not match. Preserve it for review.")
            out[lookup[ident]] = torch.from_numpy(
                np.frombuffer(blob, dtype="<f4").copy().reshape(4, 1024)
            )
            seen.add(ident)
        print(f"Cached views for {len(seen):,}/{len(rows):,} photos.", flush=True)
        fresh = 0
        for i, r in enumerate(rows):
            ident = r[0]
            if ident in seen:
                continue
            with read_image(z, r[1]) as image:
                v = encoder.encode(accuracy.visual_input(image)).cpu().float()
            if v.shape != (4, 1024) or not torch.isfinite(v).all():
                raise ValueError("Invalid image features.")
            out[i] = v
            blob = v.numpy().astype("<f4", copy=False).tobytes()
            db.execute("INSERT INTO views VALUES(?,?,?)", (ident, blob, checksum(ident, blob)))
            fresh += 1
            if fresh % 8 == 0 or fresh == 1:
                db.commit()
            if fresh % 64 == 0 or fresh == 1:
                left = len(rows) - len(seen) - fresh
                print(
                    f"{fresh + len(seen):,}/{len(rows):,} photos | about {left * (time.monotonic() - start) / 60 / fresh:.1f} min left",
                    flush=True,
                )
        db.commit()
    if not torch.isfinite(out).all() or (out.norm(dim=-1) < 1e-8).any():
        raise ValueError("Invalid cached visual features.")
    return out


def run(action, accelerated):
    if action == "check":
        accuracy.run("check", False)
        base, tuned, _ = engine.models()
        if tuned is None:
            print(
                "Balanced passed. Combined skipped because artifacts/step11/verified.pt is missing."
            )
            return
        with (
            ZipFile(catalog.RAW / "images/test/04.zip") as z,
            read_image(z, "04/830130287589651.jpg") as photo,
        ):
            with torch.inference_mode():
                expected = predict(base, tuned, base.encode(accuracy.visual_input(photo))[None])
                live = engine.locate(photo)
            for name in NAMES:
                p = live[name]["places"][0]
                err = haversine_km(
                    expected[name],
                    torch.tensor([[p["latitude"], p["longitude"]]], dtype=torch.float64),
                )
                if not err.isfinite().all() or err.item() > 0.01:
                    raise ValueError(f"Explorer does not reproduce {name}.")
        print("Four modes agree with Explorer. Balanced is the default.")
        return
    base = get_model()
    if action == "cached":
        state = final_eval.checkpoint()
        rows, x = cached(state["config"], base)
        label = "Test 04 development"
        device = state["config"]["mode"]
        parent = DEST / "development"
        indexed = False
    else:
        src, rows, state = accuracy.source00()
        profile = accelerate.selected() if accelerated else None
        if accelerated and (not profile or accelerate.cache_key(profile) != state["config"]["run"]):
            raise ValueError("No matching qualified GPU. Omit --accelerated to use PyTorch CPU.")
        device = profile or "PyTorch CPU"
        label = "Test 00"
        indexed = True
        env = dict(
            source_version(), archive=final_eval.SHA, sample=accuracy.id_hash(rows), device=device
        )
        cache_key = stamp(env)
        parent = DEST / "test00" / cache_key[:16]
        parent.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(parent / "run.lock", timeout=0)) as lock:
            lock.execute("BEGIN EXCLUSIVE")
            save(parent / "encoder.json", env)
            with AcceleratedEncoder(profile, trial) if profile else nullcontext(base) as encoder:
                x = scan(parent, src, rows, encoder, cache_key)
    tuned = engine.tuned_model(base, state)
    settings = dict(
        sample_name=label,
        device=device,
        epoch=state["epoch"],
        sample=accuracy.id_hash(rows),
        export=digest(engine.EXPORT),
        recipe=asdict(balanced.DEFAULT),
        code=digest(Path(__file__)),
        balanced=digest(Path(balanced.__file__)),
    )
    # Match the Step 15 per-image forward path for Test 00.
    parts = []
    print(f"Scoring {len(rows):,} photos with all four modes ...", flush=True)
    done = 0
    for b in x.split(1 if indexed else 64):
        parts.append(predict(base, tuned, b))
        done += len(b)
        if done % 512 == 0 or done == len(rows):
            print(f"Scored {done:,}/{len(rows):,}", flush=True)
    points = {k: torch.cat([p[k] for p in parts]).double().numpy() for k in NAMES}
    write(parent / stamp(settings)[:16], rows, points, settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "cached", "evaluate"])
    parser.add_argument(
        "--accelerated", action="store_true", help="Use the qualified GPU for Test 00."
    )
    args = parser.parse_args()
    try:
        run(args.action, args.accelerated)
    except (OSError, ValueError, RuntimeError, sqlite3.Error, KeyError) as exc:
        raise SystemExit(f"GeoAI Step 16 stopped. {exc}") from exc
