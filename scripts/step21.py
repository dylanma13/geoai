"""GeoAI Step 21. Compare Meridian with Compass. Optional local retrieval and additional views."""

import argparse
import csv
from pathlib import Path
import sqlite3
from zipfile import ZipFile, BadZipFile

import numpy as np
import torch

from ml.inference import atlas, compass, meridian, balanced, engine, precision
from ml.training import catalog, holdout
from ml.training.dataset import read_image
from ml.training.finetune import haversine_km
from scripts import accuracy, combine, step17, step18
from scripts.benchmark import save
from scripts.demo_runtime import digest
from scripts.evaluate import paired, scores

DEST = catalog.ROOT / "artifacts" / "step21"


@torch.inference_mode()
def predict(base, tuned, x, extra=None, bank=None):
    b = balanced.rank(base, x)[0]
    t = balanced.rank(tuned, x)[0]
    initial, out, prob = precision.rank(base, tuned, x, b, t)
    out["atlas"], prob["atlas"] = atlas.rank(tuned, x, initial["regional"], initial["adaptive"])
    out["compass"], prob["compass"] = compass.rank(
        tuned, x, initial["regional"], initial["adaptive"]
    )
    ranked, prob["meridian"] = meridian.rank(tuned, x, initial["regional"], initial["adaptive"])
    out["meridian"] = ranked
    if extra is not None:
        out["deep"] = meridian.more(base, tuned, x, initial, extra, ranked)
    pts = dict(balanced=b, combined=t, adaptive=initial["adaptive"])
    pts.update({k: r[0] for k, r in out.items()})
    if bank is not None:
        from scripts.local_bank import rerank

        pts["local"] = rerank(tuned, x, ranked, bank)
    return pts, prob


def score(base, tuned, x, batch=32, extra=None, bank=None):
    if not len(x) or batch < 1 or (extra is not None and len(extra) != len(x)):
        raise ValueError("Mismatched feature counts.")
    out, probabilities = [], []
    for start in range(0, len(x), batch):
        block = slice(start, start + batch)
        a, b = predict(base, tuned, x[block], None if extra is None else extra[block], bank)
        out.append(a)
        probabilities.append(b)
        done = min(start + batch, len(x))
        if done % 512 == 0 or done == len(x):
            print(f"Scored {done:,}/{len(x):,}", flush=True)

    def merge(seq):
        return {k: torch.cat([v[k] for v in seq]).double().numpy() for k in seq[0]}

    return merge(out), merge(probabilities)


def summarize(rows, points, probabilities, prior=None):
    result, errors = step17.summarize(rows, points, prior)
    result["comparisons"] = {}
    for new, old in [
        ("deep", "meridian"),
        ("deep", "compass"),
        ("local", "meridian"),
        ("meridian", "compass"),
        ("meridian", "atlas"),
        ("compass", "atlas"),
        ("compass", "ensemble"),
        ("atlas", "ensemble"),
        ("atlas", "regional"),
        ("ensemble", "regional"),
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
    spec = dict(
        precision.settings()[0]["coverage"],
        atlas=atlas.settings()[0]["coverage"],
        compass=compass.settings()[0]["coverage"],
        meridian=meridian.settings()[0]["coverage"],
    )
    result["coverage_200"] = {
        k: step18.reliability(p, errors[k], spec[k]["base_rate"]) for k, p in probabilities.items()
    }
    result["target"] = {}
    for k, v in errors.items():
        s = scores(v)
        rng = np.random.default_rng(189)
        boot = np.concatenate([s[rng.integers(0, len(s), (50, len(s)))].mean(1) for _ in range(40)])
        result["target"][k] = dict(
            above_4300=bool(s.mean() > 4300),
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


def settings(sample, cache):
    return dict(
        step18.settings(sample, cache, False),
        atlas=digest(Path(atlas.__file__)),
        atlas_model=digest(atlas.TABLE),
        atlas_bank=digest(atlas.BANK),
        compass=digest(Path(compass.__file__)),
        compass_model=digest(compass.TABLE),
        compass_bank=digest(compass.BANK),
        meridian=digest(Path(meridian.__file__)),
        meridian_model=digest(meridian.TABLE),
        meridian_bank=digest(meridian.BANK),
        step21=digest(Path(__file__)),
        default=engine.DEFAULT_MODE,
    )


@torch.inference_mode()
def check(base, tuned):
    with (
        ZipFile(catalog.RAW / holdout.ARCHIVE) as z,
        read_image(z, "04/830130287589651.jpg") as image,
    ):
        web = engine.locate(image, high_resolution=True)
        if web["default"] != engine.DEFAULT_MODE:
            raise ValueError("Unexpected default model.")
        x = base.encode(accuracy.visual_input(image))[None]
        pins, prob = predict(
            base, tuned, x, meridian.encode(base, image, meridian.settings()[0]["views"])
        )
        for name, pts in pins.items():
            p = web[name]["places"][0]
            actual = torch.tensor([[p["latitude"], p["longitude"]]], dtype=torch.float64)
            m = haversine_km(pts, actual).item() * 1000
            if not 0 <= m < 10 or (
                name in prob and abs(web[name]["p200"] - prob[name].item()) > 1e-4
            ):
                raise ValueError(f"Explorer mismatch for {name}.")
            print(f"{name:10} | difference from Explorer {m:.2f} m")
    print("Step 21 check passed. Compass is the default.")


@torch.inference_mode()
def cached_extras(base, archive, rows, folder, views):
    # Save each completed group atomically. Only embeddings are stored.
    folder.mkdir(parents=True, exist_ok=True)
    count = len(views) + views.count("tile")
    groups = []
    with ZipFile(archive) as z:
        for i in range(0, len(rows), 16):
            group = rows[i : i + 16]
            path = folder / f"{i:05}-{accuracy.id_hash(group)}.npy"
            if not path.exists():
                features = []
                for row in group:
                    with read_image(z, row[1]) as image:
                        features.append(meridian.encode(base, image, views))
                values = torch.cat(features).float().numpy()
                temp = path.with_suffix(".tmp")
                with temp.open("wb") as f:
                    np.save(f, values, allow_pickle=False)
                temp.replace(path)
            values = np.load(path, allow_pickle=False)
            if (
                values.shape != (len(group), count, 1024)
                or values.dtype != np.float32
                or not np.isfinite(values).all()
                or (np.linalg.norm(values, axis=-1) < 1e-7).any()
            ):
                raise ValueError(f"Invalid extra views at {path}")
            groups.append(torch.from_numpy(values))
            if i % 64 == 0 or i + len(group) == len(rows):
                print(f"Deep scan views {i + len(group):,}/{len(rows):,}", flush=True)
    return torch.cat(groups)


def main(action):
    base, tuned, epoch = engine.models()
    if tuned is None or epoch != 2:
        raise ValueError(
            "Step 21 requires the verified epoch 2 layers in artifacts/step11/verified.pt."
        )
    if action == "check":
        return check(base, tuned)
    rows, x, prior, key = step17.source00()
    config = settings("Test 00", key)
    bank = extra = None
    if action == "local":
        from scripts import local_bank

        bank, config["local"] = local_bank.prepare(tuned)
    if action == "deep":
        from scripts import final_eval

        views = meridian.settings()[0]["views"]
        config.update(views=views, archive=final_eval.SHA)
        archive = catalog.RAW / final_eval.ARCHIVE
        extra = cached_extras(
            base, archive, rows, DEST / "extra" / combine.stamp(config)[:16], views
        )
    output = score(base, tuned, x, extra=extra, bank=bank)
    report = write(DEST / "test00" / combine.stamp(config)[:16], rows, output, config, prior)
    for name in ("compass", "meridian", "deep", "local"):
        if name not in report["metrics"]:
            continue
        avg = report["metrics"][name]["geoscore"]
        low, high = report["target"][name]["bootstrap_95_pct"]
        print(
            f"{name} vs 4,300 | {avg - 4300:+.2f} points | mean 95% interval [{low:.2f}, {high:.2f}]"
        )
    print("Compass is the default. Prior caches and checkpoints are unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "evaluate", "local", "deep"))
    try:
        main(parser.parse_args().action)
    except (OSError, ValueError, RuntimeError, KeyError, sqlite3.Error, BadZipFile) as exc:
        raise SystemExit(f"GeoAI Step 21 stopped. {exc}") from exc
