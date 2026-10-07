"""Compare the existing training encoder to explicit OpenVINO devices, without training."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch.nn.functional import cosine_similarity

from ml.inference.osv5m import get_model
from ml.training.features import CACHE_VERSION, RUNS, selection
from ml.training.finetune import decode, gather, haversine_km

LIMITS = {
    "min_cosine": 0.999,
    "max_relative_l2": 0.05,
    "max_shift_km": 1.0,
    "max_cell_changes": 0,
    "min_speedup": 1.10,
}


def trial(folder, action, batch, timeout):
    result = folder / "result.json"
    result.unlink(missing_ok=True)
    (folder / "vectors.npy").unlink(missing_ok=True)
    cmd = [sys.executable, "-m", "ml.training.bench_worker", str(folder), action, str(batch)]
    try:
        child = subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Timed out after {timeout}s") from exc
    if child.returncode or not result.exists():
        lines = (child.stderr or child.stdout).decode("utf-8", "replace").splitlines()
        detail = " ".join(x.strip() for x in lines if x.strip())[-800:]
        raise RuntimeError(f"Worker exit {child.returncode}. {detail}")
    info = json.loads(result.read_text(encoding="utf-8"))
    if action == "export":
        return info
    return info, torch.from_numpy(np.load(folder / "vectors.npy", allow_pickle=False))


@torch.inference_mode()
def compare(base, reference, test):
    if test.shape != reference.shape or not torch.isfinite(test).all():
        raise ValueError("Invalid features")

    def predict(features):
        logits = base.classif(features)
        raw = base.reg(features).reshape(len(features), -1, 2)
        if not (torch.isfinite(logits).all() and torch.isfinite(raw).all()):
            raise ValueError("Non-finite predictions")
        cells = logits.argmax(1)
        return cells, decode(base, cells, gather(raw, cells))

    cells, gps = predict(reference)
    other, candidate = predict(test)
    shift = haversine_km(candidate, gps)
    rel = (test - reference).norm(dim=1) / reference.norm(dim=1).clamp_min(1e-9)
    return dict(
        min_cosine=cosine_similarity(reference, test).min().item(),
        max_relative_l2=rel.max().item(),
        cell_changes=int((cells != other).sum()),
        max_shift_km=shift.max().item(),
        median_shift_km=shift.quantile(0.5).item(),
    )


def agrees(m):
    return (
        m["min_cosine"] >= LIMITS["min_cosine"]
        and m["max_relative_l2"] <= LIMITS["max_relative_l2"]
        and m["max_shift_km"] <= LIMITS["max_shift_km"]
        and m["cell_changes"] <= LIMITS["max_cell_changes"]
    )


def recommend(results):
    okay = [r for r in results if r["status"] == "pass" and r["speedup"] >= LIMITS["min_speedup"]]
    return max(okay, key=lambda r: r["speedup"])["label"] if okay else "PyTorch CPU b4"


def save(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run(args, folder, output):
    rows = selection("pilot")[1][: args.images]
    members = [r[1] for r in rows]
    if len(set(members)) != args.images:
        raise ValueError("Expected distinct validation photos")
    (folder / "members.json").write_text(json.dumps(members), encoding="utf-8")
    print(f"Archive 00 | {args.images} validation photos | no feature cache or weight changes")
    print("Measuring PyTorch CPU b4 ...", flush=True)
    ref, vectors = trial(folder, "torch", 4, args.timeout)
    speed = ref["photos_per_second"]
    print(f"PyTorch CPU b4 | {speed:.2f} photos/s", flush=True)
    results = []
    report = dict(
        images=len(rows),
        image_ids=[str(r[0]) for r in rows],
        torch=str(torch.__version__),
        encoder=CACHE_VERSION,
        limits=LIMITS,
        reference=ref,
        results=results,
        complete=False,
    )
    save(output, report)
    base = get_model()
    for batch in args.batches:
        devices = [d for d in args.devices if batch == 1 or d != "NPU"]
        if not devices:
            continue
        print(f"Exporting static batch {batch} ...", flush=True)
        try:
            report.update(trial(folder, "export", batch, args.timeout))
        except (RuntimeError, ValueError, OSError) as exc:
            results.append(dict(label=f"Export b{batch}", status="error", error=str(exc)))
            print(f"Export b{batch} failed | {exc}", flush=True)
            save(output, report)
            continue
        for device in devices:
            label = f"OpenVINO {device} b{batch}"
            item = dict(label=label, device=device, batch=batch)
            print(f"Compiling and measuring {label} ...", flush=True)
            try:
                info, features = trial(folder, device, batch, args.timeout)
                metrics = compare(base, vectors, features)
                factor = info["photos_per_second"] / speed
                item.update(
                    info, **metrics, speedup=factor, status="pass" if agrees(metrics) else "review"
                )
                print(
                    f"{label} | {info['photos_per_second']:.2f} photos/s | {factor:.2f}x | "
                    f"min cosine {metrics['min_cosine']:.6f} | max relative L2 {metrics['max_relative_l2']:.4f} | "
                    f"cell changes {metrics['cell_changes']}/{len(rows)} | "
                    f"max shift {metrics['max_shift_km']:.3f} km | {item['status'].upper()}",
                    flush=True,
                )
            except (RuntimeError, ValueError, OSError) as exc:
                item.update(status="error", error=str(exc))
                print(f"{label} unavailable | {exc}", flush=True)
            results.append(item)
            save(output, report)
        for ext in ("xml", "bin"):
            (folder / f"encoder.{ext}").unlink(missing_ok=True)
    report.update(complete=True, candidate=recommend(results))
    save(output, report)
    print("Candidate for further testing:", report["candidate"])
    print("No settings changed. Report:", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=int, default=24, choices=[4, 8, 16, 24, 32, 64, 128])
    parser.add_argument(
        "--devices", nargs="+", default=["CPU", "GPU", "NPU"], choices=["CPU", "GPU", "NPU"]
    )
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4], choices=[1, 4])
    parser.add_argument("--timeout", type=int, default=600, help="Seconds allowed per subprocess")
    args = parser.parse_args()
    if args.timeout < 1 or ("NPU" in args.devices and 1 not in args.batches):
        parser.error("Use a positive timeout and include batch 1 when testing the NPU.")
    output = RUNS / "benchmark" / "report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < 2_000_000_000:
        parser.error("Allow 2 GB free for the temporary encoder.")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        run(args, Path(temp), output)


if __name__ == "__main__":
    main()
