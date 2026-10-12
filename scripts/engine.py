"""Verify both prediction paths on the cached Step 10 sample and export the tuned layers."""

import argparse
import json
import re

import torch

from ml.inference import engine
from ml.inference.osv5m import get_model
from ml.training.finetune import haversine_km
from scripts import refine, scale
from scripts.evaluate import metrics
from scripts.train import atomic_save


def check_records(state, report, rows, run, mode):
    cfg = state["config"]
    history = report["validation"]
    best = max(history["epochs"], key=lambda entry: entry["metrics"]["geoscore"])
    if (
        cfg != report["config"]
        or cfg["run"] != run
        or cfg["mode"] != mode
        or history["chosen"] != state["epoch"]
        or state["epoch"] != best["epoch"]
        or state["validation"] != best["metrics"]
    ):
        raise ValueError("Step 10 checkpoint, run or validation results differ.")
    records = report["records"]
    if (
        len(rows) != scale.SAMPLE
        or len(records) != len(rows)
        or any(
            r["id"] != str(row[0]) or r["truth"] != list(row[2:4])
            for r, row in zip(records, rows, strict=True)
        )
    ):
        raise ValueError("Step 10 sample order, size or coordinates differ.")


@torch.inference_mode()
def compare(model, fused, records, name, score):
    expected = torch.tensor([r[name] for r in records], dtype=torch.float64)
    gps = torch.tensor([r["truth"] for r in records], dtype=torch.float64)
    points = torch.cat([engine.rank(model, part)[0] for part in fused.split(64)])
    gap = haversine_km(points, expected)
    actual = metrics(haversine_km(points, gps).numpy())["geoscore"]
    if not torch.isfinite(gap).all() or gap.max() > 0.01 or not abs(actual - score) < 0.01:
        raise ValueError(f"Cannot reproduce {name} predictions. No export made.")
    print(f"{name:10} | GeoScore {actual:.2f} | maximum difference {gap.max() * 1000:.3f} m")


def verify(run, mode):
    folder = refine.DEST / run / mode
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    state = torch.load(folder / "candidate.pt", map_location="cpu", weights_only=True)
    rows, _, fused, _ = scale.inputs(run, mode)
    check_records(state, report, rows, run, mode)
    base = get_model()
    tuned = engine.tuned_model(base, state)
    print(f"Comparing {len(rows):,} cached photos against Step 10 | epoch {state['epoch']}")
    for model, name, metric in ((base, "original", "fusion"), (tuned, "tuned", "tuned_fusion")):
        compare(model, fused, report["records"], name, report["metrics"][metric]["geoscore"])
    engine.EXPORT.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(engine.EXPORT, dict(state, format=1, verified_rows=len(rows)))
    print(f"Step 11 verification passed. Saved {engine.EXPORT}")
    print("Restart GeoAI Studio if it is already running. Original model unchanged.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify"])
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--cpu", action="store_true", help="Only for a Step 10 run in the cpu folder"
    )
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{20}", args.run):
        parser.error("Use the 20-character run ID from Step 10.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    verify(args.run, "cpu" if args.cpu else "accelerated")


if __name__ == "__main__":
    main()
