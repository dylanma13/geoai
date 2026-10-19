"""GeoAI Step 18. Compare Regional with local, ensemble and optional five-view estimates."""

import argparse
import csv
import hashlib
from pathlib import Path
import sqlite3
import time
from zipfile import ZipFile, BadZipFile

import numpy as np
import torch

from ml.inference import balanced, detail, engine, precision
from ml.training import catalog, holdout
from ml.training.dataset import read_image
from ml.training.finetune import haversine_km
from scripts import accuracy, combine, final_eval, step17
from scripts.benchmark import save
from scripts.demo_runtime import digest
from scripts.evaluate import paired, scores

DEST = catalog.ROOT / "artifacts" / "step18"


@torch.inference_mode()
def predict(base, tuned, x, extra=None):
    b = balanced.rank(base, x)[0]
    t = balanced.rank(tuned, x)[0]
    initial, out, prob = precision.rank(base, tuned, x, b, t, extra)
    pts = dict(balanced=b, combined=t, adaptive=initial["adaptive"])
    pts.update({k: r[0] for k, r in out.items()})
    return pts, prob


def score(base, tuned, x, extra=None, batch=32):
    if not len(x) or (extra is not None and len(extra) != len(x)):
        raise ValueError("Mismatched feature counts.")
    out, probabilities = [], []
    for start in range(0, len(x), batch):
        block = slice(start, start + batch)
        a, b = predict(base, tuned, x[block], None if extra is None else extra[block])
        out.append(a)
        probabilities.append(b)
        done = min(start + batch, len(x))
        if done % 512 == 0 or done == len(x):
            print(f"Scored {done:,}/{len(x):,}", flush=True)

    def merge(seq):
        return {k: torch.cat([v[k] for v in seq]).double().numpy() for k in seq[0]}

    return merge(out), merge(probabilities)


def reliability(prediction, error, base_rate):
    p = np.asarray(prediction, dtype=float)
    if p.shape != error.shape or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid confidence estimates.")
    hit = (error <= 200).astype(float)
    bins = []
    for k in range(5):
        use = np.minimum((p * 5).astype(int), 4) == k
        if use.any():
            bins.append(
                dict(
                    start=k * 0.2,
                    count=int(use.sum()),
                    predicted=float(p[use].mean()),
                    observed=float(hit[use].mean()),
                )
            )
    return dict(
        mean=float(p.mean()),
        observed=float(hit.mean()),
        brier=float(((p - hit) ** 2).mean()),
        constant=float(((base_rate - hit) ** 2).mean()),
        base_rate=base_rate,
        bins=bins,
    )


def summarize(rows, points, probabilities, prior=None):
    result, errors = step17.summarize(rows, points, prior)
    result["comparisons"] = {}
    for new, old in [
        ("refined", "regional"),
        ("ensemble", "regional"),
        ("ensemble", "refined"),
        ("detail", "regional"),
        ("detail", "ensemble"),
    ]:
        if new not in errors:
            continue
        a, b = errors[old], errors[new]
        result["comparisons"][new + "_vs_" + old] = dict(
            paired(a, b, [row[6] for row in rows]),
            over_2500km_change=int((b > 2500).sum() - (a > 2500).sum()),
            large_misses_avoided=int(((a > 2500) & (b <= 2500)).sum()),
            large_misses_added=int(((a <= 2500) & (b > 2500)).sum()),
            p90_delta_km=float(np.percentile(b, 90) - np.percentile(a, 90)),
        )
    spec = precision.settings()[0]["coverage"]
    result["coverage_200"] = {
        k: reliability(p, errors[k], spec[k]["base_rate"]) for k, p in probabilities.items()
    }
    result["target"] = {}
    for k, v in errors.items():
        s = scores(v)
        rng = np.random.default_rng(189)
        boot = np.concatenate([s[rng.integers(0, len(s), (50, len(s)))].mean(1) for _ in range(40)])
        result["target"][k] = dict(
            above_4000=bool(s.mean() > 4000),
            bootstrap_95_pct=np.percentile(boot, [2.5, 97.5]).tolist(),
        )
    return result, errors


def write(folder, rows, output, config, prior=None):
    points, probabilities = output
    result, errors = summarize(rows, points, probabilities, prior)
    result["run"] = config
    folder.mkdir(exist_ok=True, parents=True)
    temp = folder / "predictions.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["photo_id", "true_lat", "true_lon"]
            + [k + "_" + f for k in points for f in ("lat", "lon", "km")]
            + [k + "_p200" for k in probabilities]
        )
        for i, row in enumerate(rows):
            writer.writerow(
                [row[0], *row[2:4]]
                + [v for k in points for v in (*points[k][i], errors[k][i])]
                + [p[i] for p in probabilities.values()]
            )
    temp.replace(folder / "predictions.csv")
    save(folder / "report.json", result)
    accuracy.show(result)
    for k, t in result["coverage_200"].items():
        print(f"{k} 200 km Brier {t['brier']:.4f} | constant {t['constant']:.4f} (lower is better)")
    print("Report saved to", folder / "report.json")
    return result


def settings(sample, cache, hd):
    return dict(
        step17.settings(sample),
        cache=cache,
        precision=digest(Path(precision.__file__)),
        table=digest(precision.TABLE),
        references=digest(precision.BANK),
        detail=digest(Path(detail.__file__)) if hd else None,
        step18=digest(Path(__file__)),
    )


@torch.inference_mode()
def fifth(base, archive, rows, folder):
    """Resume by verified groups of eight. Never write into the frozen Step 16 cache."""
    from PIL import __version__ as pillow_version

    key = combine.stamp(
        dict(
            version=digest(Path(detail.__file__)),
            pillow=pillow_version,
            **combine.source_version(),
            sample=accuracy.id_hash(rows),
            archive=final_eval.SHA,
        )
    )
    dest = folder / key[:16]
    dest.mkdir(parents=True, exist_ok=True)
    out = torch.empty(len(rows), 1024)
    start = time.monotonic()
    encoded = 0
    with ZipFile(archive) as z:
        for offset in range(0, len(rows), 8):
            group = rows[offset : offset + 8]
            path = dest / f"{offset:05}.bin"
            salt = (key + accuracy.id_hash(group)).encode()
            block = out[offset : offset + len(group)]
            if path.exists():
                data = path.read_bytes()
                check, blob = data[:32], data[32:]
                if len(blob) != block.numel() * 4 or hashlib.sha256(salt + blob).digest() != check:
                    raise ValueError(
                        f"Damaged Step 18 detail cache. Move this file aside and resume: {path}"
                    )
                block.copy_(
                    torch.from_numpy(np.frombuffer(blob, dtype="<f4").copy().reshape(-1, 1024))
                )
            else:
                images = []
                for row in group:
                    with read_image(z, row[1]) as im:
                        images.append(detail.detail_tensor(im))
                for shape in sorted({v.shape for v in images}):
                    ids = [i for i, v in enumerate(images) if v.shape == shape]
                    block[ids] = detail.detail_encode(base, torch.stack([images[i] for i in ids]))
                encoded += len(group)
                if not block.isfinite().all() or (block.norm(dim=1) < 1e-8).any():
                    raise ValueError("Invalid detail embedding.")
                blob = block.numpy().astype("<f4", copy=False).tobytes()
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(hashlib.sha256(salt + blob).digest() + blob)
                tmp.replace(path)
            count = offset + len(group)
            if count == 8 or count % 64 == 0 or count == len(rows):
                print(
                    f"Detail {count:,}/{len(rows):,} | {encoded:,} new | "
                    f"{(time.monotonic() - start) / 60:.1f} min elapsed",
                    flush=True,
                )
    if not out.isfinite().all() or (out.norm(dim=1) < 1e-8).any():
        raise ValueError("Invalid detail cache.")
    return out


@torch.inference_mode()
def check(base, tuned):
    with (
        ZipFile(catalog.RAW / holdout.ARCHIVE) as z,
        read_image(z, "04/830130287589651.jpg") as image,
    ):
        web = engine.locate(image, high_resolution=True)
        if web["default"] != engine.DEFAULT_MODE:
            raise ValueError("Unexpected Explorer default.")
        x = base.encode(accuracy.visual_input(image))[None]
        extra = detail.detail_encode(base, detail.detail_tensor(image)[None])
        pins, prob = predict(base, tuned, x, extra)
        for name, pts in pins.items():
            p = web[name]["places"][0]
            actual = torch.tensor([[p["latitude"], p["longitude"]]], dtype=torch.float64)
            m = haversine_km(pts, actual).item() * 1000
            if not 0 <= m < 10 or (
                name in prob and abs(web[name]["p200"] - prob[name].item()) > 1e-4
            ):
                raise ValueError(f"Explorer mismatch for {name}.")
            print(f"{name:10} | difference from Explorer {m:.2f} m")
    print("Step 18 check passed. Compass is the default.")


def main(action):
    base, tuned, epoch = engine.models()
    if tuned is None or epoch != 2:
        raise ValueError(
            "Step 18 requires the verified epoch 2 layers in artifacts/step11/verified.pt."
        )
    if action == "check":
        return check(base, tuned)
    rows, x, prior, key = step17.source00()
    hd = action == "detail"
    config = settings("Test 00", key, hd)
    extra = None
    if hd:
        print("Adding one CPU view per photo. Completed batches are reusable.", flush=True)
        extra = fifth(base, catalog.RAW / final_eval.ARCHIVE, rows, DEST / "detail-cache")
    output = score(base, tuned, x, extra)
    write(DEST / "test00" / combine.stamp(config)[:16], rows, output, config, prior)
    print("Compass is the default. Checkpoints and earlier evaluation files are unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "evaluate", "detail"))
    try:
        main(parser.parse_args().action)
    except (OSError, ValueError, RuntimeError, KeyError, sqlite3.Error, BadZipFile) as exc:
        raise SystemExit(f"GeoAI Step 18 stopped. {exc}") from exc
