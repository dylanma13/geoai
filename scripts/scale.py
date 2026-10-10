"""Step 9. Expand the training reference collection and test the effect of its size."""

import argparse
from contextlib import closing, nullcontext
from hashlib import sha256
from http.client import IncompleteRead
import json
import re
import shutil
import sqlite3
import time
import zipfile

import torch

from ml.inference.osv5m import get_model
from ml.scale_gallery import write as gallery
from ml.retrieval import hypotheses, combine, PARAMETERS
from ml.training import download, prepare, scale
from ml.training.accelerated import AcceleratedEncoder
from ml.training.catalog import RAW, ROOT, DATA, DB, NUM_SHARDS, relative, connect, FILES
from ml.training.features import RUNS, selection, fingerprint, CACHE_VERSION
from ml.training.finetune import haversine_km
from ml.views import VERSION, FUSION_WEIGHT, select, votes
from scripts import multiview as mv
from scripts.accelerate import cache_key, selected
from scripts.benchmark import save, trial
from scripts.evaluate import metrics, paired
from scripts.retrieve import features, test_data

DEST = ROOT / "artifacts" / "step9"
SAMPLE = 2048


def plan(n, run, mode):
    if not download.plan(n):
        raise ValueError("Insufficient data volume space.")
    reserve = 0
    remaining = 0
    for i in range(n):
        name = relative(i)
        path = RAW / name
        file = path if path.exists() else download.part_path(path)
        remaining += max(0, FILES[name]["bytes"] - (file.stat().st_size if file.is_file() else 0))
        if i:
            cache = store_path(run, mode, i)
            reserve += max(0, 250_000_000 - (cache.stat().st_size if cache.is_file() else 0))
    free = shutil.disk_usage(ROOT).free
    same_volume = DATA.stat().st_dev == ROOT.stat().st_dev
    print(
        f"Additional vector storage budget: {reserve / 1e9:.2f} GB | project drive free: {free / 1e9:.2f} GB"
    )
    print(
        f"Target: {n} total training ZIPs | first archive reused | about {n * 50_000:,} raw photos before filtering"
    )
    if free < reserve + 5_000_000_000 + (remaining if same_volume else 0):
        raise ValueError("Allow space for the data, vector caches and temporary model export.")


def store_path(run, mode, i):
    return DEST / run / mode / f"references-{i:02}.sqlite3"


def inputs(run, mode):
    print("Checking the original training split and Step 8 sample ...", flush=True)
    groups = selection("archive")
    old = RUNS / "acceleration" / run / "archive" / "report.json"
    config = json.loads(old.read_text(encoding="utf-8"))["config"]
    if (
        config["preset"] != "archive"
        or config["data"] != fingerprint(groups)
        or cache_key(config["acceleration"]) != run
        or config["acceleration"]["environment"]["encoder"] != CACHE_VERSION
    ):
        raise ValueError("The original Step 4 training split or encoder has changed.")
    folder = mv.DEST / run
    name = f"remainder-sample-{SAMPLE}" + ("-cpu" if mode == "cpu" else "")
    report = folder / name / "report.json"
    if not report.is_file():
        raise ValueError(
            f"Missing {report}. Use the same Step 8 --remainder --limit {SAMPLE} device mode."
        )
    ref = json.loads(report.read_text(encoding="utf-8"))
    rows, full, source = test_data(run, groups[0])
    order = mv.sample_order(rows, SAMPLE, True)
    subset = [rows[i] for i in order]
    if (
        ref["run"] != run
        or ref["version"] != VERSION
        or ref["source"] != source["sample_fingerprint"]
        or ref["seed"] != mv.SEED
        or ref["fusion_weight"] != FUSION_WEIGHT
        or not ref.get("remainder")
        or ref["images"] != len(subset)
        or len(subset) != SAMPLE
    ):
        raise ValueError("Step 8 settings or sample size differ.")
    mv.verify_previous(ref, subset)
    key = "|".join([VERSION, CACHE_VERSION, run, mode, ref["source"]])
    x = full[order]
    fused = torch.empty_like(x)
    with closing(connect(folder / f"views-{mode}.sqlite3", readonly=True)) as db:
        for i, r in enumerate(subset):
            hit = db.execute(
                "SELECT vec,digest FROM views WHERE source=? AND id=?", (key, r[0])
            ).fetchone()
            if hit is None or sha256(hit[0]).digest() != hit[1]:
                raise ValueError(f"Missing or corrupted Step 8 views for image {r[0]}.")
            fused[i] = (1 - FUSION_WEIGHT) * x[i] + FUSION_WEIGHT * mv.from_blob(hit[0], 3).mean(0)
    return subset, x, fused, ref


@torch.inference_mode()
def confirm(model, fused, rows, ref):
    positions, logits = [], []
    for batch in fused.split(64):
        loc, _, score = hypotheses(model, batch)
        positions.append(loc)
        logits.append(score)
    loc, score = torch.cat(positions), torch.cat(logits)
    fusion = select(loc, votes(loc, loc, score))
    expected = torch.tensor(
        [r["predictions"]["fusion"] for r in ref["records"]], dtype=torch.float64
    )
    if (
        not torch.isfinite(fusion).all()
        or not torch.isfinite(expected).all()
        or haversine_km(fusion, expected).max() > 0.01
    ):
        raise ValueError("Cached views did not reproduce the Step 8 predictions within 10 m.")
    gps = torch.tensor([r[2:4] for r in rows], dtype=torch.float64)
    scores = metrics(haversine_km(fusion, gps).numpy())
    if any(abs(scores[k] - v) > 0.005 for k, v in ref["metrics"]["fusion"].items()):
        raise ValueError("Step 8 fusion scores differ.")
    print(
        f"Step 8 fusion reproduced | {len(rows):,} photos | GeoScore {scores['geoscore']:.2f}",
        flush=True,
    )
    return loc, score.softmax(1), fusion, gps


def matrix(run, mode, i, rows):
    if not i:
        return scale.validate(features(RUNS / f"features-ov-{run}.sqlite3", rows), len(rows))
    return scale.stored(store_path(run, mode, i), scale.identity(run, i, rows), len(rows))


def catalog_rows(db, i, blocked):
    rows, rejects = scale.training_rows(db, i, blocked)
    if db.execute(
        """SELECT 1 FROM samples s JOIN labels l USING(id)
                     JOIN val_sequences v ON l.seq=v.seq WHERE s.shard=? AND s.val=0 LIMIT 1""",
        (i,),
    ).fetchone():
        raise ValueError("Reference and validation sequences overlap. Check the local catalog.")
    return rows, rejects


def blocks(run, mode, summary, blocked):
    with closing(connect(DB, readonly=True)) as db:
        for item in summary:
            i = item["archive"]
            rows, _ = catalog_rows(db, i, blocked)
            if scale.identity(run, i, rows) != item["identity"]:
                raise ValueError("Reference membership changed during evaluation.")
            print(f"Searching archive {i:02} | {len(rows):,} references", flush=True)
            yield matrix(run, mode, i, rows), rows


@torch.inference_mode()
def retrieve(run, mode, summary, blocked, queries, loc, prob):
    total = sum(r["references"] for r in summary)
    center = (sum(torch.tensor(r["sum"], dtype=torch.float64) for r in summary) / total).float()
    found = scale.search_blocks(queries, center, blocks(run, mode, summary, blocked))
    gps, weight = scale.neighbors(found)
    examples = []
    for ids, seq, scores in zip(
        found.ids.tolist(), found.seq.tolist(), found.scores.tolist(), strict=True
    ):
        seen, items = set(), []
        for ident, group, sim in zip(ids, seq, scores, strict=True):
            if group not in seen:
                items.append(dict(id=str(ident), cosine=sim))
                seen.add(group)
            if len(items) == 3:
                break
        examples.append(items)
    return combine(loc, prob, gps, weight)["hybrid"], examples


def build(run, mode, n, encoder, blocked, queries, loc, prob):
    summary = []
    small = None
    codes, cells = set(), set()
    for i in range(n):
        path = RAW / relative(i)
        print(f"Verifying training archive {i:02} ...", flush=True)
        download.verify(path, relative(i))
        with closing(connect(DB, readonly=True)) as db:
            rows, rejected = catalog_rows(db, i, blocked)
        codes.update(r[6] for r in rows if r[6])
        cells.update(r[7] for r in rows)
        key = scale.identity(run, i, rows)
        print(f"Archive {i:02} | references {len(rows):,} | excluded {rejected}", flush=True)
        if i and encoder is not None:
            scale.encode(store_path(run, mode, i), key, rows, path, encoder)
        vectors = matrix(run, mode, i, rows)
        item = dict(
            archive=i,
            identity=key,
            references=len(rows),
            excluded=rejected,
            sum=vectors.sum(0, dtype=torch.float64).tolist(),
        )
        summary.append(item)
        del vectors, rows
        if i == 0:
            small, examples = retrieve(run, mode, summary, blocked, queries, loc, prob)
    print(
        f"Training references: {sum(item['references'] for item in summary):,} | "
        f"{len(codes):,} country/territory codes | {len(cells):,} geocells",
        flush=True,
    )
    outputs = {"fusion_00": small}
    if n > 1:
        outputs["fusion_expanded"], examples = retrieve(
            run, mode, summary, blocked, queries, loc, prob
        )
    for item in summary:
        del item["sum"]
    return outputs, examples, dict(archives=summary, country_codes=len(codes), cells=len(cells))


def compare(outputs, rows, gps):
    errors = {k: haversine_km(points, gps).numpy() for k, points in outputs.items()}
    stats = {k: metrics(v) for k, v in errors.items()}
    for k, m in stats.items():
        print(
            f"{k:16} | GeoScore {m['geoscore']:.2f} | median {m['median_km']:.2f} km | "
            f"within 25 km {m['within_25km_pct']:.2f}% | within 200 km {m['within_200km_pct']:.2f}%"
        )
    comparisons = {}
    for b in list(outputs)[1:]:
        for a in ["fusion", "fusion_00"] if b == "fusion_expanded" else ["fusion"]:
            delta = paired(errors[a], errors[b], [r[6] for r in rows])
            lo, hi = delta["bootstrap_95_pct"]
            delta["moved"] = int((outputs[a] != outputs[b]).any(1).sum())
            comparisons[b + "_vs_" + a] = delta
            print(
                f"{b} vs {a} | GeoScore {delta['geoscore_delta']:+.2f} | paired 95% interval "
                f"[{lo:+.2f}, {hi:+.2f}] | {delta['moved']} moved | within 25 km "
                f"{delta['gained_25km']} gained, {delta['lost_25km']} lost"
            )
    records = [
        dict(
            id=str(row[0]),
            predictions={k: v[i].tolist() for k, v in outputs.items()},
            error_km={k: float(v[i]) for k, v in errors.items()},
        )
        for i, row in enumerate(rows)
    ]
    return dict(metrics=stats, paired=comparisons, records=records)


def run(action, run_id, n, mode):
    if action in ("plan", "expand"):
        plan(n, run_id, mode)
    if action == "plan":
        print("Plan only. No downloads or encoding.")
        return
    rows, x, fused, previous = inputs(run_id, mode)
    model = get_model()
    loc, prob, fusion, gps = confirm(model, fused, rows, previous)
    print(
        "Screening references for test IDs, camera sequences and exact Test 04 duplicates ...",
        flush=True,
    )
    blocked = scale.exclusions()
    if any(r[0] not in blocked.ids or r[6] not in blocked.sequences for r in rows):
        raise ValueError("Incomplete test exclusion list.")
    context = nullcontext(None)
    if action == "expand":
        if mode == "accelerated":
            profile = selected()
            if not profile or cache_key(profile) != run_id:
                raise ValueError("Use your original qualified Step 4 encoder.")
            print("Reference encoder:", profile["label"], flush=True)
            context = AcceleratedEncoder(profile, trial)
        else:
            context = nullcontext(model)
        prepare.prepare(n)
    with prepare.writer(), context as encoder:
        results, examples, bank = build(run_id, mode, n, encoder, blocked, x, loc, prob)
    report = compare(dict(fusion=fusion, **results), rows, gps)
    for record, items in zip(report["records"], examples, strict=True):
        record["matches"] = items
    report.update(
        run=run_id,
        mode=mode,
        images=len(rows),
        source=previous["source"],
        retrieval=PARAMETERS,
        bank=bank,
        version=1,
        shards=n,
        query="Step 8 remainder",
    )
    folder = DEST / run_id / mode / f"shards-{n:02}"
    folder.mkdir(exist_ok=True, parents=True)
    save(folder / "report.json", report)
    print(f"Report: {folder / 'report.json'}")
    with closing(connect(DB, readonly=True)) as db:
        gallery(folder / "gallery.html", report, rows, db)
    print(f"Gallery: {folder / 'gallery.html'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=["plan", "evaluate", "expand"],
        help="plan checks disk space, evaluate uses local data only, expand prepares and evaluates.",
    )
    parser.add_argument("--run", required=True, help="Qualified archive run ID from Step 8.")
    parser.add_argument(
        "--shards",
        type=int,
        required=True,
        help=f"Total archive count including 00, 1 to {NUM_SHARDS}.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Use a completed CPU Step 8 sample and CPU for new references.",
    )
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{20}", args.run) or not 1 <= args.shards <= NUM_SHARDS:
        parser.error("Check the 20-character run ID and cumulative archive count.")
    if args.action == "expand" and args.shards == 1:
        parser.error("Use evaluate --shards 1 for the original reference set.")
    if not DB.is_file():
        raise ValueError("Existing Step 3 catalog required. Check GEOAI_DATA.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    start = time.monotonic()
    if args.action == "plan":
        run("plan", args.run, args.shards, "cpu" if args.cpu else "accelerated")
        return
    DEST.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(DEST / "scale.lock", timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        run(args.action, args.run, args.shards, "cpu" if args.cpu else "accelerated")
    print(f"Step 9 finished in {time.monotonic() - start:.1f} s. No training or website changes.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Run the same command to resume the expansion.")
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        sqlite3.Error,
        zipfile.BadZipFile,
        IncompleteRead,
    ) as exc:
        raise SystemExit(f"Step 9 stopped. {exc}") from exc
