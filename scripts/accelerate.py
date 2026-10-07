"""Qualify FP32 encoders on all pilot validation photos, independently of training."""

import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
import tempfile

import torch

from ml.inference.osv5m import get_model
from ml.training import bench_worker
from ml.training.features import CACHE_VERSION, RUNS, selection
from ml.training.finetune import decode, gather, haversine_km
from scripts.benchmark import LIMITS, agrees, compare, save, trial

PROFILE = RUNS / "acceleration" / "report.json"
OPTIONS = {("CPU32", 4), ("GPU32", 4), ("GPU32", 1)}
FALLBACK = "PyTorch CPU b4"


def environment():
    import openvino as ov
    import torchvision

    source = Path(bench_worker.__file__).read_bytes().replace(b"\r\n", b"\n")
    return dict(
        encoder=CACHE_VERSION,
        worker=hashlib.sha256(source).hexdigest(),
        torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),
        openvino=ov.__version__,
        version=1,
    )


@torch.inference_mode()
def flips(base, reference, candidate, rows):
    def predict(x):
        scores, ids = base.classif(x).topk(2, dim=1)
        top = ids[:, 0]
        raw = base.reg(x).view(len(x), -1, 2)
        return top, scores[:, 0] - scores[:, 1], decode(base, top, gather(raw, top))

    a, margin, pos = predict(reference)
    b, other_margin, other_pos = predict(candidate)
    truth = torch.tensor([[r[2], r[3]] for r in rows], dtype=torch.float64)
    errors = haversine_km(pos, truth)
    other_errors = haversine_km(other_pos, truth)
    shifts = haversine_km(pos, other_pos)
    return [
        dict(
            image_id=str(rows[i][0]),
            reference_cell=int(a[i]),
            device_cell=int(b[i]),
            reference_margin=float(margin[i]),
            device_margin=float(other_margin[i]),
            reference_error_km=float(errors[i]),
            device_error_km=float(other_errors[i]),
            shift_km=float(shifts[i]),
        )
        for i in (a != b).nonzero().flatten().tolist()
    ]


def winner(results, speed):
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("Invalid reference speed")
    passed = [
        r
        for r in results
        if (r["action"], r["batch"]) in OPTIONS
        and r["status"] == "pass"
        and agrees(r)
        and r["executed_on"]
        and all(d.split(".")[0] == r["action"][:-2] for d in r["executed_on"])
        and math.isfinite(r["photos_per_second"])
        and r["photos_per_second"] >= LIMITS["min_speedup"] * speed
    ]
    return max(passed, key=lambda r: r["photos_per_second"], default=None)


def selected():
    """Only completed runs on the current software, encoder and 128 image IDs count."""
    if not PROFILE.is_file():
        raise ValueError("Run python -m scripts.accelerate before using --accelerated.")
    report = json.loads(PROFILE.read_text(encoding="utf-8"))
    ids = [str(r[0]) for r in selection("pilot")[1]]
    if (
        not report.get("complete")
        or report.get("environment") != environment()
        or len(set(ids)) != 128
        or report.get("image_ids") != ids
    ):
        raise ValueError(
            "Incomplete or outdated qualification. Run python -m scripts.accelerate again."
        )
    best = winner(report["results"], report["reference"]["photos_per_second"])
    if not best:
        print("No qualified speedup. Using the original PyTorch CPU and its cache.")
        return None
    return dict(
        environment=report["environment"],
        **{k: best[k] for k in ("action", "label", "batch", "device_name", "executed_on")},
    )


def cache_key(profile):
    return hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()[:20]


def check(base, folder, rows, ref, speed, action, batch):
    strict = (action, batch) in OPTIONS
    label = (
        f"OpenVINO {action[:-2]} FP32 b{batch}" if strict else "GPU default b1 (diagnostic only)"
    )
    print(f"Testing {label} on {len(rows)} photos ...", flush=True)
    result = dict(label=label, action=action, batch=batch)
    try:
        info, features = trial(folder, action, batch, 600)
        metrics = compare(base, ref, features)
        changed = flips(base, ref, features, rows) if metrics["cell_changes"] else []
        status = ("pass" if agrees(metrics) else "review") if strict else "diagnostic"
        ratio = info["photos_per_second"] / speed
        result.update(info, **metrics, speedup=ratio, status=status, changed_photos=changed)
        print(
            f"{label} | {info['photos_per_second']:.2f} photos/s | {ratio:.2f}x | "
            f"min cosine {metrics['min_cosine']:.7f} | max relative L2 {metrics['max_relative_l2']:.6f} | "
            f"cell changes {len(changed)}/{len(rows)} | max shift {metrics['max_shift_km']:.4f} km | "
            f"{status.upper()}",
            flush=True,
        )
        for f in changed[:3]:
            print(
                f"  Photo {f['image_id']} | prediction gap {f['shift_km']:.2f} km | "
                f"GPS error: PyTorch {f['reference_error_km']:.2f} km, device {f['device_error_km']:.2f} km | "
                f"PyTorch top-two logit gap {f['reference_margin']:.5f}",
                flush=True,
            )
    except (RuntimeError, ValueError, OSError) as exc:
        result.update(status="error", error=str(exc))
        print(f"{label} unavailable | {exc}", flush=True)
    return result


def qualify(folder):
    rows = selection("pilot")[1]
    ids = [str(r[0]) for r in rows]
    if len(rows) != 128 or len(set(ids)) != 128:
        raise ValueError("Expected 128 distinct pilot validation photos")
    report = dict(
        image_ids=ids, environment=environment(), limits=LIMITS, results=[], complete=False
    )
    save(PROFILE, report)
    members = folder / "members.json"
    members.write_text(json.dumps([r[1] for r in rows]), encoding="utf-8")
    print("Measuring PyTorch CPU b4 on 128 pilot validation photos ...", flush=True)
    info, ref = trial(folder, "torch", 4, 600)
    if ref.shape != (128, 1024) or not torch.isfinite(ref).all():
        raise ValueError("Invalid PyTorch reference")
    speed = info["photos_per_second"]
    print(f"PyTorch CPU b4 | {speed:.2f} photos/s", flush=True)
    report.update(reference=info)
    save(PROFILE, report)
    base = get_model()
    for batch, actions in [(4, ["CPU32", "GPU32"]), (1, ["GPU32", "GPU"])]:
        print(f"Exporting batch {batch} ...", flush=True)
        try:
            trial(folder, "export", batch, 600)
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"Export b{batch} failed | {exc}", flush=True)
            report.setdefault("export_errors", {})[str(batch)] = str(exc)
            continue
        for action in actions:
            # Replay the original 24-photo GPU trial only to diagnose disagreements.
            n = 24 if action == "GPU" else len(rows)
            members.write_text(json.dumps([r[1] for r in rows[:n]]), encoding="utf-8")
            item = check(base, folder, rows[:n], ref[:n], speed, action, batch)
            report["results"].append(item)
            save(PROFILE, report)
        for ext in ("xml", "bin"):
            (folder / f"encoder.{ext}").unlink(missing_ok=True)
    best = winner(report["results"], speed)
    choice = best["label"] if best else FALLBACK
    report.update(complete=True, selected=choice)
    save(PROFILE, report)
    print(f"Selected for --accelerated: {choice}")
    print(f"Report: {PROFILE}")
    print("Qualification complete. Training, feature caches and website weights unchanged.")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    PROFILE.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(PROFILE.parent).free < 2_000_000_000:
        raise ValueError("Allow at least 2 GB for the temporary encoder.")
    with closing(sqlite3.connect(RUNS / "training.lock", timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        with tempfile.TemporaryDirectory(dir=PROFILE.parent) as folder:
            qualify(Path(folder))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Repeat qualification before using --accelerated.")
    except (RuntimeError, OSError, ValueError, sqlite3.Error) as exc:
        raise SystemExit(f"Qualification stopped. {exc}") from exc
