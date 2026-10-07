"""Fixed, nested development subsets and reusable frozen-encoder features."""

import hashlib
import random
import sqlite3
import time
import zipfile
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import torch

from ml.inference.osv5m import transform
from ml.inference.weights import DIGEST

from .catalog import DB, RAW, ROOT, VERSION, check_version, connect, relative
from .dataset import read_image, rows_for

RUNS = ROOT / "artifacts" / "step4"
ARCHIVE = RAW / relative(0)
# The input pixels and encoder must match on a cache hit.
SOURCE = (ROOT / "ml/inference/osv5m.py").read_bytes().replace(b"\r\n", b"\n")
CACHE_VERSION = hashlib.sha256(SOURCE + (VERSION + DIGEST).encode()).hexdigest()
CACHE = RUNS / ("features-" + CACHE_VERSION[:16] + ".sqlite3")
SIZES = {"smoke": (32, 16), "pilot": (512, 128), "archive": (None, None)}


def selection(preset):
    if not DB.exists() or not ARCHIVE.is_file():
        raise ValueError("Run Step 3 prepare --shards 1 first. Check the GEOAI_DATA setting.")
    groups = []
    with closing(connect(DB, readonly=True)) as db:
        check_version(db)
        archive = db.execute("SELECT size FROM shards WHERE shard=0").fetchone()
        if not archive or archive[0] != ARCHIVE.stat().st_size:
            raise ValueError("The first training archive is missing or incomplete.")
        for val, target in enumerate(SIZES[preset]):
            rows = rows_for(db, 0, val)
            random.Random(42 + val).shuffle(rows)
            if not rows or (target and len(rows) < target):
                raise ValueError("Insufficient examples for this run.")
            groups.append(rows[:target])
    if set(r[0] for r in groups[0]).intersection(r[0] for r in groups[1]):
        raise ValueError("Image ID shared across splits.")
    return groups


def fingerprint(groups):
    h = hashlib.sha256(CACHE_VERSION.encode())
    for val, rows in enumerate(groups):
        for row in rows:
            h.update(repr((val, row)).encode())
    return h.hexdigest()


def open_cache(cache=CACHE):
    RUNS.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(cache, timeout=10)
    db.execute("CREATE TABLE IF NOT EXISTS features (id INTEGER PRIMARY KEY, vector BLOB NOT NULL)")
    return db


def cache_features(model, groups, chunk=4, *, cache=CACHE, prepare=None, source_archive=None):
    """Commit each small batch, so the same command can safely be interrupted."""
    with closing(open_cache(cache)) as db:
        ids = {row[0] for row in db.execute("SELECT id FROM features")}
        missing = [r for rows in groups for r in rows if r[0] not in ids]
        total = sum(map(len, groups))
        print(
            f"Features ready: {total - len(missing):,}/{total:,}. New images: {len(missing):,}.",
            flush=True,
        )
        if not missing:
            return
        if prepare is not None:
            prepare()
        started = time.perf_counter()
        with zipfile.ZipFile(source_archive or ARCHIVE) as archive:
            for pos in range(0, len(missing), chunk):
                batch = missing[pos : pos + chunk]
                tensors = []
                for row in batch:
                    with read_image(archive, row[1]) as im:
                        tensors.append(transform(im))
                with torch.inference_mode():
                    vectors = model.encode(torch.stack(tensors)).float().contiguous()
                    if vectors.shape != (len(batch), 1024) or not torch.isfinite(vectors).all():
                        raise ValueError("The image encoder returned invalid features.")
                    records = [(r[0], v.numpy().tobytes()) for r, v in zip(batch, vectors)]
                with db:
                    db.executemany("INSERT OR IGNORE INTO features VALUES (?,?)", records)
                done = pos + len(batch)
                if pos == 0 or done == len(missing) or done % (16 if total < 1000 else 100) < chunk:
                    rate = done / (time.perf_counter() - started)
                    left = (len(missing) - done) / rate / 60
                    print(
                        f"Encoded {done:,}/{len(missing):,} new photos | {rate:.2f} photos/s | "
                        f"about {left:.1f} min left in this pass",
                        flush=True,
                    )
        print(f"Feature pass: {time.perf_counter() - started:.1f} s for {len(missing):,} photos.")


@dataclass
class Split:
    features: torch.Tensor
    cells: torch.Tensor
    gps: torch.Tensor

    def __len__(self):
        return len(self.cells)


def load_split(rows, *, cache=CACHE):
    x = torch.empty((len(rows), 1024), dtype=torch.float32)
    with closing(open_cache(cache)) as db:
        for i, row in enumerate(rows):
            data = db.execute("SELECT vector FROM features WHERE id=?", (row[0],)).fetchone()
            if not data or len(data[0]) != 4096:
                raise ValueError(f"Incomplete feature for image {row[0]}. Check {cache}.")
            x[i] = torch.frombuffer(bytearray(data[0]), dtype=torch.float32)
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite cached features.")
    return Split(
        x,
        torch.tensor([r[4] for r in rows], dtype=torch.long),
        torch.tensor([[r[2], r[3]] for r in rows], dtype=torch.float64),
    )
