"""Resumable, sequential downloads restricted to the official training files."""

from hashlib import file_digest
from http.client import IncompleteRead
from pathlib import Path
from shutil import disk_usage
from time import sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .catalog import FILES, RAW, REVISION, DB, DATA, relative, NUM_SHARDS

BASE = f"https://huggingface.co/datasets/osv5m/osv5m/resolve/{REVISION}/"


def selection(shards):
    if not 1 <= shards <= NUM_SHARDS:
        raise ValueError(f"Choose a total from 1 through {NUM_SHARDS}.")
    return ["train.csv"] + [relative(i) for i in range(shards)]


def part_path(path):
    return path.with_suffix(path.suffix + ".part")


def plan(shards):
    names = selection(shards)
    size = sum(FILES[name]["bytes"] for name in names)
    remaining = 0
    for name in names:
        if name == "train.csv" and DB.is_file():
            continue
        path = RAW / name
        active = path if path.exists() else part_path(path)
        n = active.stat().st_size if active.is_file() else 0
        expected = FILES[name]["bytes"]
        if n > expected or (path.exists() and n != expected):
            raise ValueError(f"Unexpected size for {active}. Move it aside and retry.")
        remaining += expected - n
    volume = DATA
    while not volume.exists():
        volume = volume.parent
    free = disk_usage(volume).free
    print(f"Data directory: {DATA}")
    print(f"First {shards} training ZIP(s) plus metadata: {size / 1e9:.2f} GB total")
    print(
        f"Remaining download: {remaining / 1e9:.2f} GB if range requests work. Disk free: {free / 1e9:.2f} GB."
    )
    print("Budget another 5 GB for the index, temporary files and free space.")
    return free >= remaining + 5_000_000_000


def verify(path, name):
    spec = FILES[name]
    if path.stat().st_size != spec["bytes"]:
        raise ValueError(f"File size mismatch for {path}.")
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(f"Checksum failed for {path}. Move this file aside, then retry.")


def transfer(url, part: Path, size: int):
    offset = part.stat().st_size if part.exists() else 0
    if offset > size:
        raise ValueError(f"Oversized partial file. Move {part} aside.")
    if offset == size:
        return
    request = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
    with urlopen(request, timeout=120) as response:
        if response.status == 200:
            offset = 0
        elif (
            response.status != 206
            or response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}"
        ):
            raise ValueError("Server returned a different byte range. Partial file preserved.")
        if disk_usage(part.parent).free < size - offset + 500_000_000:
            raise ValueError("Insufficient free disk space to complete the current file.")
        last = -1
        with part.open("ab" if offset else "wb") as f:
            while chunk := response.read(4 * 1024**2):
                if f.tell() + len(chunk) > size:
                    raise ValueError("Received more data than expected.")
                f.write(chunk)
                pct = int(100 * f.tell() / size)
                if pct != last:
                    print(f"\r{part.stem}   {pct:3d}%", end="", flush=True)
                    last = pct
            if f.tell() < size:
                raise ConnectionError("Download stopped early.")
        print()


def fetch(name, raw=RAW):
    size = FILES[name]["bytes"]
    path = raw / name
    if path.exists():
        verify(path, name)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = part_path(path)
    for attempt in range(4):
        try:
            transfer(BASE + name, part, size)
            break
        except (OSError, IncompleteRead) as exc:
            if attempt == 3 or (
                isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504)
            ):
                raise
            print(f"\nNetwork retry {attempt + 1}/3 for {name}", flush=True)
            sleep(2 ** (attempt + 1))
    print(f"Verifying {name} ...", flush=True)
    verify(part, name)
    part.replace(path)
    return path
