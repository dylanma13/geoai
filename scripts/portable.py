"""Step 13. Assemble and verify a private GeoAI Explorer folder on this computer."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
from zipfile import ZipFile, ZIP_STORED

from ml.training.catalog import ROOT, DATA, RAW, FILES, relative
from scripts.demo_runtime import digest

DEST = ROOT.parent / "GeoAI-Demo"
WINDOWS = os.name == "nt"
PYTHON = Path("runtime/python.exe" if WINDOWS else "runtime/bin/python3.12")
LIB = Path("runtime/Lib" if WINDOWS else "runtime/lib/python3.12")
BASE = Path(sys.base_prefix)
SITE = Path(sysconfig.get_path("purelib"))
LAYERS = "artifacts/step11/verified.pt"
APP = (
    """
backend/__init__.py backend/app/__init__.py backend/app/main.py backend/app/studio.py
backend/app/explorer.py backend/app/explorer_ui/app.js backend/app/explorer_ui/index.html
backend/app/explorer_ui/style.css backend/app/explorer_ui/world.js frontend/public/earth.svg
ml/__init__.py ml/objects.py ml/retrieval.py ml/views.py ml/signs.py
ml/inference/__init__.py ml/inference/engine.py ml/inference/locations.py ml/inference/balanced.py
ml/inference/regional.py ml/inference/regional.json ml/inference/detail.py
ml/inference/meridian.py ml/inference/meridian.json ml/inference/meridian.npz
ml/inference/compass.py ml/inference/compass.json ml/inference/compass.npz
ml/inference/atlas.py ml/inference/atlas.json ml/inference/atlas.npz
ml/inference/precision.py ml/inference/precision.json ml/inference/references.npz
ml/inference/osv5m.py ml/inference/places.json ml/inference/weights.py
ml/training/__init__.py ml/training/catalog.py ml/training/dataset.py ml/training/features.py
ml/training/finetune.py ml/training/refine.py ml/training/osv5m_files.json
ml/training/download.py ml/training/holdout.py third_party/OSV5M-LICENSE.txt
models/osv5m/pytorch_model.bin models/street/yolox_s.onnx
""".split()
    + [LAYERS]
)


def normalized(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def library_files():
    # Include the interpreter's standard library and native dependencies.
    exe = (
        BASE / "python.exe"
        if WINDOWS and (BASE / "python.exe").is_file()
        else Path(sys._base_executable)
    )
    yield exe, PYTHON
    if WINDOWS:
        for source in (*BASE.glob("*.dll"), *BASE.glob("*.pyd")):
            yield source, Path("runtime") / source.name
        for source in (BASE / "DLLs").glob("*"):
            if source.suffix.lower() in {".pyd", ".dll", ".cat"}:
                yield source, Path("runtime/DLLs") / source.name
    else:
        for source in (BASE / "lib").glob("libpython3.12.so*"):
            yield source, Path("runtime/lib") / source.name
    std = Path(sysconfig.get_path("stdlib"))
    if not (std / "encodings" / "__init__.py").is_file():
        raise ValueError("A standard CPython 3.12 installation is required.")
    for path, dirs, names in os.walk(std):
        dirs[:] = [
            n
            for n in dirs
            if n.lower()
            not in {"site-packages", "dist-packages", "__pycache__", "idlelib", "test", "ensurepip"}
        ]
        for name in names:
            source = Path(path) / name
            if source.suffix.lower() in {".pyc", ".pyo", ".pth"} or name in {
                "sitecustomize.py",
                "usercustomize.py",
            }:
                continue
            yield source, LIB / source.relative_to(std)
    for source in (BASE / "LICENSE.txt", std / "LICENSE.txt", BASE / "LICENSE"):
        if source.is_file():
            yield source, Path("runtime/PYTHON-LICENSE.txt")
            break


def packages(basic_language=False):
    # Only copy files recorded by the locked distributions in the active environment.
    with (ROOT / "uv.lock").open("rb") as f:
        lock = {(p["name"], p["version"]) for p in tomllib.load(f)["package"]}
    required = {
        "torch",
        "torchvision",
        "fastapi",
        "pillow",
        "uvicorn",
        "onnxruntime",
        "rapidocr",
        "lingua-language-detector",
        "opencv-python-headless",
    }
    if basic_language:
        required.discard("lingua-language-detector")
    for dist in importlib.metadata.distributions(path=[str(SITE)]):
        name = normalized(dist.name)
        if basic_language and name == "lingua-language-detector":
            continue
        if name in {"openvino", "openvino-telemetry"} or (name, dist.version) not in lock:
            continue
        required.discard(name)
        for entry in dist.files or []:
            rel = Path(str(entry))
            if (
                not rel.parts
                or rel.is_absolute()
                or rel.drive
                or ".." in rel.parts
                or "__pycache__" in rel.parts
                or rel.suffix in {".pyc", ".pyo", ".pth"}
                or rel.name == "direct_url.json"
                or rel.parts[:2] == ("torch", "include")
            ):
                continue
            source = SITE / rel
            if source.is_file():
                yield source, LIB / "site-packages" / rel
    if required:
        raise ValueError(
            "Missing locked packages: "
            + ", ".join(sorted(required))
            + ". Run from the GeoAI folder with --extra ml --extra ocr."
        )


def inventory(basic_language=False):
    if sys.version_info[:2] != (3, 12) or sys.implementation.name != "cpython":
        raise ValueError("Build with the project's Python 3.12 environment.")
    if not (ROOT / LAYERS).is_file():
        raise ValueError("Step 11 verified.pt is missing. Complete Step 11 verification first.")
    items = {Path(name): ROOT / name for name in APP}
    items[Path("geoai.py")] = ROOT / "scripts/demo_runtime.py"
    for source, dest in library_files():
        items[dest] = source
    for source, dest in packages(basic_language):
        items[dest] = source
    for file in items.values():
        if not file.is_file():
            raise ValueError(f"Missing file: {file}")
    return items


def examples(folder):
    from backend.app import explorer
    from ml.training.holdout import ARCHIVE, FILES as holdout

    source = explorer.PHOTOS
    if not source.exists():
        print("Test 04 unavailable. Exporting upload-only mode with an internal test image.")
        return [], None, None
    size, expected = holdout[ARCHIVE]
    if source.stat().st_size != size or digest(source) != expected:
        raise ValueError("Test 04 differs from the pinned archive. Check Step 4.7.")
    dest = folder / "demo-data/raw/osv5m" / ARCHIVE
    dest.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(source) as archive, ZipFile(dest, "x", ZIP_STORED) as small:
        for member in explorer.SAMPLES.values():
            info = archive.getinfo(member)
            if not 0 < info.file_size <= explorer.studio.limit:
                raise ValueError("Unexpected sample size.")
            small.writestr(member, archive.read(info))
        body = archive.read(explorer.SAMPLES["street"])
    return list(explorer.SAMPLES), "street", body


def launchers(folder):
    for name, args in (("Start GeoAI", ""), ("Check GeoAI", " --check")):
        if WINDOWS:
            text = (
                '@echo off\nsetlocal\ncd /d "%~dp0"\n'
                '"%~dp0runtime\\python.exe" -I -B -S -X utf8 "%~dp0geoai.py"'
                + args
                + "\n"
                + ("pause\n" if args else "if errorlevel 1 pause\n")
            )
            (folder / (name + ".cmd")).write_text(text, encoding="ascii", newline="\r\n")
        else:
            path = folder / (name + ".sh")
            path.write_text(
                '#!/bin/sh\ncd "$(dirname "$0")" || exit 1\n'
                "exec ./runtime/bin/python3.12 -I -B -S -X utf8 geoai.py" + args + "\n"
            )
            path.chmod(0o755)
    (folder / "README.txt").write_text(
        "GeoAI Explorer | Local personal demo\n\n"
        "On Windows double-click Start GeoAI.cmd and keep the window open.\n"
        "Use the local address shown if your browser does not open. Press Ctrl+C to stop.\n"
        "Check GeoAI runs the local file and inference checks. Keep this folder together.\n"
        "This copy includes your model weights and runtime. Keep it off public repositories.\n"
        "Model and example source: OSV-5M. Map and place names: Natural Earth.\n"
        "Street detector: YOLOX-S. Text recognition: RapidOCR.\n"
        "Rebuild from the original project after changing weights or source code.\n",
        encoding="utf-8",
    )


def check(folder):
    if not all((folder / p).is_file() for p in (PYTHON, "geoai.py", "bundle.json")):
        raise ValueError(f"No complete GeoAI demo at {folder}. Run build first.")
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        not in {"VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "GEOAI_DATA", "__PYVENV_LAUNCHER__"}
    }
    subprocess.run(
        [str(folder / PYTHON), "-I", "-B", "-S", "-X", "utf8", str(folder / "geoai.py"), "--check"],
        cwd=folder,
        env=env,
        check=True,
    )


def build(dest, basic_language=False):
    if dest.exists() or dest.is_symlink():
        raise ValueError(f"{dest} already exists. Use check or choose a new --output folder.")
    if dest.is_relative_to(ROOT) or dest.is_relative_to(DATA) or dest.is_relative_to(BASE):
        raise ValueError("Choose a separate folder outside the project, interpreter and dataset.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("Checking Python, locked packages, verified layers and disk space ...", flush=True)
    basic_language = WINDOWS or basic_language
    if basic_language:
        print(
            "Language clues: sign phrases and Japanese kana. Lingua excluded from this demo.",
            flush=True,
        )
    files = inventory(basic_language)
    size = sum(p.stat().st_size for p in files.values())
    if shutil.disk_usage(dest.parent).free < size + 512_000_000:
        raise ValueError(
            f"Allow at least {size / 1e9 + 0.52:.2f} GB free space on the output drive."
        )
    print(
        f"Copying {len(files):,} files | about {size / 1e9:.2f} GB | no training archives",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix=".geoai-", dir=dest.parent) as work:
        stage = Path(work) / "demo"
        stage.mkdir()
        for i, (name, source) in enumerate(files.items(), 1):
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if name == PYTHON:
                target.chmod(0o755)
            if i % 4000 == 0:
                print(f"  Copied {i:,}/{len(files):,}", flush=True)
        if basic_language:
            page = stage / "backend/app/explorer_ui/index.html"
            html = page.read_text(encoding="utf-8")
            page.write_text(
                html.replace(
                    "Read signs and identify language",
                    "Read signs · language clues from common phrases and Japanese kana",
                ),
                encoding="utf-8",
            )
        launchers(stage)
        names, key, body = examples(stage)
        print("Running the same photo through the project and the private copy ...", flush=True)
        from scripts.demo_runtime import probe

        expected = probe(body)
        hashes = {
            p.relative_to(stage).as_posix(): digest(p) for p in stage.rglob("*") if p.is_file()
        }
        spec = dict(
            version=1,
            basic_language=basic_language,
            samples=names,
            probe=key,
            expected=expected,
            files=hashes,
        )
        (stage / "bundle.json").write_text(
            json.dumps(spec, indent=1, allow_nan=False), encoding="utf-8"
        )
        check(stage)
        if dest.exists():
            raise ValueError(
                "Output folder appeared while building. Existing folder left unchanged."
            )
        stage.rename(dest)
    print(f"GeoAI demo ready: {dest}")
    print("Original project, training data and caches unchanged.")


PARK = DATA / "GeoAI-Review-Train-01-04"
PARK_IDS = (1, 2, 3, 4)


def folder_size(folder):
    total = 0
    for path, dirs, names in os.walk(folder):
        base = Path(path)
        dirs[:] = [d for d in dirs if not (base / d).is_symlink() and not (base / d).is_junction()]
        for name in names:
            file = base / name
            if not file.is_symlink() and file.is_file():
                total += file.stat().st_size
    return total


def storage(dest):
    print(f"Read-only storage report | {DATA}")
    print("Sizes in decimal GB. Physical disk usage may differ.")
    for label, path in (
        ("Training ZIP folder", RAW / "images/train"),
        ("Test ZIP folder", RAW / "images/test"),
        ("Processed catalog", DATA / "processed/osv5m"),
        ("Original models", ROOT / "models"),
        ("Project artifacts and caches", ROOT / "artifacts"),
        ("Standalone demo", dest),
        ("Review folder", PARK),
    ):
        print(f"{label:30} {folder_size(path) / 1e9:8.2f} GB")
    print("Training archives eligible for review by size (park verifies contents):")
    total = 0
    for n in PARK_IDS:
        name = relative(n)
        path = RAW / name
        if path.is_file() and not path.is_symlink() and path.stat().st_size == FILES[name]["bytes"]:
            total += path.stat().st_size
            print(f"  {path} | {path.stat().st_size / 1e9:.2f} GB")
    print(f"Potential reclaim after separate removal: {total / 1e9:.2f} GB.")
    print("Keep Archive 00, all test data, CSVs, catalog, features, reports, weights and code.")
    print("Parking moves files on this disk and frees no space by itself.")


def safe_folder(path):
    if path.is_symlink() or path.is_junction() or (path.exists() and not path.is_dir()):
        raise ValueError(f"Expected a normal directory: {path}")


def plan_moves(restore=False):
    for directory in (RAW, RAW / "images", RAW / "images/train", PARK):
        safe_folder(directory)
    moves = []
    for i in PARK_IDS:
        name = relative(i)
        active = RAW / name
        parked = PARK / active.name
        src, dst = (parked, active) if restore else (active, parked)
        if src.is_symlink() or dst.is_symlink():
            raise ValueError(f"Archive links are not supported: {src.name}")
        if not src.exists():
            continue
        if dst.exists():
            raise ValueError(f"Destination already exists: {dst}")
        print(f"Checking pinned archive {src} ...", flush=True)
        before = src.stat()
        if (
            not src.is_file()
            or before.st_size != FILES[name]["bytes"]
            or digest(src) != FILES[name]["sha256"]
        ):
            raise ValueError(f"Unexpected training ZIP. Nothing moved: {src}")
        moves.append((src, dst, before))
    return moves


def move_archives(dest, restore=False):
    if not restore:
        if dest.is_relative_to(PARK):
            raise ValueError("Keep the demo outside the review folder.")
        # Require a working demo from the same source weights before touching any ZIP.
        for name in (LAYERS, "models/osv5m/pytorch_model.bin", "models/street/yolox_s.onnx"):
            if not (dest / name).is_file() or digest(dest / name) != digest(ROOT / name):
                raise ValueError(
                    "Demo is missing or uses different weights. Check the selected demo."
                )
        check(dest)
    moves = plan_moves(restore)
    if not moves:
        print("No eligible files to move.")
        return
    target = moves[0][1].parent
    target.mkdir(parents=True, exist_ok=True)
    if any(s.st_dev != target.stat().st_dev for _, _, s in moves):
        raise ValueError("Archive and review folder must share a filesystem.")
    done = []
    try:
        for src, dst, stamp in moves:
            current = src.stat()
            if (
                not os.path.samestat(stamp, current)
                or current.st_size != stamp.st_size
                or current.st_mtime_ns != stamp.st_mtime_ns
                or src.is_symlink()
                or dst.exists()
                or dst.is_symlink()
            ):
                raise ValueError("Files changed during verification. No overwrite allowed.")
            src.rename(dst)
            done.append((src, dst))
            print(f"Moved {src.name} to {target}")
    except BaseException:
        for src, dst in reversed(done):
            if not src.exists() and not src.is_symlink() and dst.is_file():
                dst.rename(src)
        raise
    if restore:
        print("Training archives restored.")
    else:
        print(
            f"Parked {len(done)} verified ZIPs ({sum(x.st_size for _, _, x in moves) / 1e9:.2f} GB)."
        )
        print(f"Review folder: {PARK}")
        print(
            "No files deleted. Use restore before running earlier training or expansion commands."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "check", "storage", "park", "restore"])
    parser.add_argument(
        "--output", type=Path, default=DEST, help="Separate demo folder. Defaults to ../GeoAI-Demo"
    )
    parser.add_argument(
        "--basic-language",
        action="store_true",
        help="Keep OCR, sign phrases and kana detection. Omit Lingua (automatic on Windows).",
    )
    args = parser.parse_args()
    dest = args.output.expanduser().resolve()
    if args.action == "build":
        build(dest, basic_language=args.basic_language)
    elif args.action == "check":
        check(dest)
    elif args.action == "storage":
        storage(dest)
    else:
        from ml.training.prepare import writer

        with writer():
            move_archives(dest, restore=args.action == "restore")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"GeoAI Step 13 stopped: {exc}") from exc
