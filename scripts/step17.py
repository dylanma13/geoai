"""GeoAI Step 17. Validate the app, or score the existing Step 16 Test 00 cache."""

import argparse
import csv
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile

import numpy as np
import torch

from ml.inference import balanced, engine, regional
from ml.training import catalog, holdout
from ml.training.dataset import read_image
from ml.training.finetune import haversine_km
from scripts import accuracy, combine, final_eval
from scripts.benchmark import save
from scripts.demo_runtime import digest
from scripts.evaluate import paired

DEST = catalog.ROOT / "artifacts" / "step17"


def cached_views(path, rows, key):
    """Strictly read-only, including on failed or interrupted runs."""
    lookup = {r[0]: i for i, r in enumerate(rows)}
    if len(lookup) != len(rows) or not lookup:
        raise ValueError("Invalid evaluation IDs.")
    values = torch.empty(len(rows), 4, 1024)
    seen = set()
    with closing(catalog.connect(path.resolve(), readonly=True)) as db:
        for ident, blob, checksum in db.execute("SELECT id,vec,checksum FROM views"):
            if (
                ident not in lookup
                or ident in seen
                or len(blob) != 16384
                or hashlib.sha256(f"{key}/{ident}/".encode() + blob).digest() != checksum
            ):
                raise ValueError("Unexpected or damaged Step 16 feature cache.")
            values[lookup[ident]] = torch.from_numpy(
                np.frombuffer(blob, dtype="<f4").copy().reshape(4, 1024)
            )
            seen.add(ident)
    if len(seen) != len(rows) or not values.isfinite().all() or (values.norm(dim=2) < 1e-8).any():
        raise ValueError("The Step 16 feature cache is incomplete.")
    return values


def source00():
    _, rows, state = accuracy.source00()
    if state["epoch"] != 2:
        raise ValueError("Expected the verified epoch 2 heads.")
    sample = accuracy.id_hash(rows)
    env = dict(combine.source_version(), archive=final_eval.SHA, sample=sample)
    matches = []
    for src in (combine.DEST / "test00").glob("*/encoder.json"):
        info = json.loads(src.read_text(encoding="utf-8"))
        key = combine.stamp(info)
        if key[:16] != src.parent.name or any(info.get(k) != v for k, v in env.items()):
            continue
        for old in src.parent.glob("*/report.json"):
            ref = json.loads(old.read_text(encoding="utf-8"))
            meta = ref["run"]
            if (
                ref["sample"] == sample
                and meta["export"] == digest(engine.EXPORT)
                and meta["device"] == info["device"]
                and meta["balanced"] == digest(Path(balanced.__file__))
                and ref["n"] == len(rows)
                and combine.stamp(meta)[:16] == old.parent.name
            ):
                matches.append((info["device"] != "PyTorch CPU", key, src.parent, ref))
    if not matches:
        raise ValueError(
            "No matching completed Step 16 Test 00 cache. Check the project, export and Python environment."
        )
    _, key, folder, ref = max(matches, key=lambda m: (m[0], m[1]))
    print(
        f"Reusing {len(rows):,} sets of four image views from {folder.name}. No image encoding.",
        flush=True,
    )
    x = cached_views(folder / "views.sqlite3", rows, key)
    return rows, x, ref, key


@torch.inference_mode()
def predict(base, tuned, x, diagnostics=False):
    b = balanced.rank(base, x)[0]
    t = balanced.rank(tuned, x)[0]
    output = regional.rank(base, tuned, x, b, t, diagnostics=diagnostics)
    points = dict(
        balanced=b, combined=t, adaptive=output["adaptive"], regional=output["regional"][0]
    )
    if diagnostics:
        points.update(no_scale_votes=output["no_scale_votes"], no_refine=output["no_refine"])
    return points


@torch.inference_mode()
def score(base, tuned, x, batch=1, diagnostics=False):
    results = []
    done = 0
    for group in x.split(batch):
        results.append(predict(base, tuned, group, diagnostics))
        done += len(group)
        if done % 512 == 0 or done == len(x):
            print(f"Scored {done:,}/{len(x):,}", flush=True)
    return {k: torch.cat([p[k] for p in results]).double().numpy() for k in results[0]}


def summarize(rows, points, prior=None):
    result, errors = accuracy.report(rows, points)
    if prior is not None:
        for key in ("balanced", "combined"):
            for field in ("geoscore", "median_km", "over_2500km", "within_25km"):
                if abs(result["metrics"][key][field] - prior["metrics"][key][field]) > 0.005:
                    raise ValueError(
                        f"Could not reproduce Step 16 {key} {field}. Check the source cache."
                    )
        print("Both Step 16 reference scores reproduced.")
    result["comparisons"] = {}
    for new, old in (
        ("regional", "combined"),
        ("regional", "balanced"),
        ("adaptive", "combined"),
        ("regional", "no_scale_votes"),
        ("regional", "no_refine"),
    ):
        if old not in errors:
            continue
        a, b = errors[old], errors[new]
        result["comparisons"][new + "_vs_" + old] = dict(
            paired(a, b, [row[6] for row in rows]),
            over_2500km_change=int((b > 2500).sum() - (a > 2500).sum()),
            large_misses_avoided=int(((a > 2500) & (b <= 2500)).sum()),
            large_misses_added=int(((a <= 2500) & (b > 2500)).sum()),
            p90_delta_km=float(np.percentile(b, 90) - np.percentile(a, 90)),
        )
    result["balanced_recipe"] = result.pop("recipe")
    result["sequences"] = len(set(r[6] for r in rows))
    return result, errors


def write(folder, rows, points, settings, prior=None):
    result, errors = summarize(rows, points, prior)
    result["run"] = settings
    folder.mkdir(exist_ok=True, parents=True)
    tmp = folder / "predictions.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        csvout = csv.writer(stream)
        csvout.writerow(
            ["photo_id", "true_lat", "true_lon"]
            + [k + "_" + f for k in points for f in ("lat", "lon", "km")]
        )
        for i, row in enumerate(rows):
            csvout.writerow(
                [row[0], *row[2:4]] + [v for k in points for v in (*points[k][i], errors[k][i])]
            )
    tmp.replace(folder / "predictions.csv")
    save(folder / "report.json", result)
    accuracy.show(result)
    print("Report saved to", folder / "report.json")
    return result


def settings(sample):
    return dict(
        sample=sample,
        epoch=2,
        export=digest(engine.EXPORT),
        calibration=digest(regional.TABLE),
        inference=digest(Path(regional.__file__)),
        runner=digest(Path(__file__)),
        torch=str(torch.__version__),
    )


def main(action):
    base, tuned, epoch = engine.models()
    if tuned is None or epoch != 2:
        raise ValueError("Step 17 needs artifacts/step11/verified.pt from epoch 2.")
    if action == "check":
        with (
            ZipFile(catalog.RAW / holdout.ARCHIVE) as z,
            read_image(z, "04/830130287589651.jpg") as image,
        ):
            web = engine.locate(image)
            with torch.inference_mode():
                got = predict(base, tuned, base.encode(accuracy.visual_input(image))[None])
        for name, pts in got.items():
            p = web[name]["places"][0]
            dist = haversine_km(
                pts, torch.tensor([[p["latitude"], p["longitude"]]], dtype=torch.float64)
            )
            if not dist.isfinite().all() or dist.item() > 0.01:
                raise ValueError(f"{name} and Explorer disagree.")
            print(f"{name:10} | difference from Explorer {dist.item() * 1000:.2f} m")
        print("GeoAI Step 17 check passed.")
        return
    rows, x, ref, key = source00()
    config = dict(settings("Test 00"), cache=key)
    result = score(base, tuned, x)
    write(DEST / "test00" / combine.stamp(config)[:16], rows, result, config, ref)
    print("Compass is the default. The encoder, weights and previous results are unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "evaluate"))
    try:
        main(parser.parse_args().action)
    except (OSError, ValueError, RuntimeError, KeyError, sqlite3.Error) as exc:
        raise SystemExit(f"GeoAI Step 17 stopped. {exc}") from exc
