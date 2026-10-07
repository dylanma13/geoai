"""Run from the GeoAI root with uv run --locked --extra ml python -m scripts.train smoke."""

import argparse
import json
import os
import sqlite3
import time
from contextlib import closing

import torch

from ml.inference.osv5m import get_model
from ml.inference.weights import ModelError
from ml.training.features import (
    CACHE,
    RUNS,
    SIZES,
    cache_features,
    fingerprint,
    load_split,
    selection,
)
from ml.training.finetune import Heads, evaluate, train_epoch


def atomic_save(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".json":
        temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        torch.save(data, temp)
    os.replace(temp, path)


def describe(label, metrics):
    print(
        f"{label:10} | GeoScore {metrics['geoscore']:.2f} | median {metrics['median_km']:.2f} km | "
        f"within 25 km {metrics['within_25km_pct']:.1f}% | loss {metrics['loss']:.5f}",
        flush=True,
    )


def publish(folder, state):
    report = {k: state[k] for k in ("config", "baseline", "epochs", "best_epoch", "best_metrics")}
    report["best_source"] = "baseline" if state["best_epoch"] == 0 else "candidate"
    if state["best_epoch"]:
        atomic_save(
            folder / "best.pt",
            {
                "config": state["config"],
                "epoch": state["best_epoch"],
                "weights": state["best_weights"],
            },
        )
    atomic_save(folder / "report.json", report)


def run(preset, folder, profile=None, features_only=False):
    groups = selection(preset)
    config = {
        "version": 1,
        "preset": preset,
        "data": fingerprint(groups),
        "train": len(groups[0]),
        "validation": len(groups[1]),
        "epochs": 2 if preset == "smoke" else 3,
        "learning_rate": 0.00002,
        "batch_size": 8 if preset == "smoke" else 32,
        "selection": "max_validation_geoscore",
    }
    print(
        f"Archive 00 | {preset} | {config['train']:,} train | {config['validation']:,} validation"
    )
    cache = CACHE
    if profile:
        from scripts.accelerate import cache_key

        config["acceleration"] = profile
        cache = RUNS / ("features-ov-" + cache_key(profile) + ".sqlite3")
        print(f"Qualified encoder: {profile['label']} | cache: {cache.name}", flush=True)
    latest = folder / "last.pt"
    state = None
    if latest.exists() and not features_only:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError(
                f"Run inputs changed. Preserve and move {folder} before starting a new run."
            )
        publish(folder, state)
        describe("Baseline", state["baseline"])
        for entry in state["epochs"]:
            describe("Epoch " + str(entry["epoch"]), entry["validation"])
        if len(state["epochs"]) == config["epochs"]:
            print("Run already complete. Nothing was retrained.")
            return state

    print("Verifying the original model ...", flush=True)
    base = get_model().eval().requires_grad_(False)
    if profile:
        from ml.training.accelerated import AcceleratedEncoder
        from scripts.benchmark import trial

        with AcceleratedEncoder(profile, trial) as encoder:
            cache_features(encoder, groups, chunk=16, cache=cache, prepare=encoder.prepare)
    else:
        cache_features(base, groups)
    train, val = [load_split(rows, cache=cache) for rows in groups]
    if features_only:
        print(
            f"Features verified: {len(train):,} training and {len(val):,} validation. No training performed."
        )
        return None
    heads = Heads(base)
    params = heads.trainable()
    print(f"Trainable head parameters: {sum(p.numel() for p in params.values()):,}")
    optimizer = torch.optim.AdamW(params.values(), lr=config["learning_rate"], weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    if state:
        heads.restore(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
    else:
        baseline = evaluate(base, heads, val)
        describe("Baseline", baseline)
        state = {
            "config": config,
            "baseline": baseline,
            "epochs": [],
            "best_epoch": 0,
            "best_metrics": baseline,
            "best_weights": None,
        }

    for epoch in range(len(state["epochs"]) + 1, config["epochs"] + 1):
        before = heads.snapshot()
        lr = optimizer.param_groups[0]["lr"]
        training = train_epoch(base, heads, train, optimizer, epoch, config["batch_size"])
        after = heads.snapshot()
        for prefix in ("classif.", "reg."):
            if not any(not torch.equal(before[k], after[k]) for k in after if k.startswith(prefix)):
                raise ValueError(f"No update detected for {prefix} Check the gradients.")
        validation = evaluate(base, heads, val)
        schedule.step()
        state["epochs"].append(
            {"epoch": epoch, "lr": lr, "training": training, "validation": validation}
        )
        if validation["geoscore"] > state["best_metrics"]["geoscore"]:
            state.update(best_epoch=epoch, best_metrics=validation, best_weights=after)
        state.update(
            weights=after, optimizer=optimizer.state_dict(), schedule=schedule.state_dict()
        )
        atomic_save(latest, state)
        publish(folder, state)
        describe(f"Epoch {epoch}", validation)
    return state


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune GeoAI prediction heads on the first indexed archive."
    )
    parser.add_argument(
        "preset", choices=SIZES, help="smoke: 32/16; pilot: 512/128; archive: all of ZIP 00"
    )
    parser.add_argument(
        "--accelerated",
        action="store_true",
        help="Use the selection from scripts.accelerate, with an isolated OpenVINO cache.",
    )
    parser.add_argument(
        "--features-only", action="store_true", help="Encode and verify photos, then stop."
    )
    args = parser.parse_args()
    preset = args.preset
    RUNS.mkdir(exist_ok=True, parents=True)
    started = time.perf_counter()
    with closing(sqlite3.connect(RUNS / "training.lock", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise ValueError("A training run is active. Please run one at a time.") from exc
        profile = None
        folder = RUNS / preset
        if args.accelerated:
            from scripts.accelerate import selected, cache_key

            profile = selected()
            if profile:
                folder = RUNS / "acceleration" / cache_key(profile) / preset
        folder.mkdir(exist_ok=True, parents=True)
        state = run(preset, folder, profile, args.features_only)
    if args.features_only:
        print(
            f"Feature check complete in {time.perf_counter() - started:.1f} s. Website weights unchanged."
        )
        return
    chosen = "original baseline" if state["best_epoch"] == 0 else f"epoch {state['best_epoch']}"
    print(f"Best development GeoScore: {chosen}. Website weights unchanged.")
    print(f"Report: {folder / 'report.json'}")
    print(f"GeoAI {preset} complete. This invocation took {time.perf_counter() - started:.1f} s.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Rerun the same command to resume.")
    except (OSError, ValueError, sqlite3.Error, ModelError, RuntimeError) as exc:
        raise SystemExit(f"Training stopped. {exc}") from exc
