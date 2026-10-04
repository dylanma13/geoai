"""OSV-5M training metadata. All persistent state stays under the local data folder."""

import csv
import hashlib
import json
import math
import os
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("GEOAI_DATA", ROOT / "data")).expanduser().resolve()
RAW = DATA / "raw" / "osv5m"
PROCESSED = DATA / "processed" / "osv5m"
DB = PROCESSED / "catalog.sqlite3"
MANIFEST = json.loads(Path(__file__).with_name("osv5m_files.json").read_text(encoding="utf-8"))
REVISION = MANIFEST["revision"]
FILES = MANIFEST["files"]
VERSION = "v1:" + REVISION
CELLS = 11399
NUM_SHARDS = len(FILES) - 1


def relative(shard):
    if not 0 <= shard < NUM_SHARDS:
        raise ValueError("Invalid training archive number.")
    return f"images/train/{shard:02}.zip"


def connect(path=DB, readonly=False):
    if readonly:
        db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    else:
        db = sqlite3.connect(path)
    db.execute("PRAGMA cache_size=-98304")
    db.execute("PRAGMA temp_store=FILE")
    return db


def check_version(db):
    if db.execute("SELECT version FROM metadata").fetchone() != (VERSION,):
        raise ValueError("The local catalog was made with a different pipeline or source revision.")


@lru_cache(maxsize=300000)
def validation_tile(tile):
    # Stable across Python versions and runs. Never use Python's randomized hash().
    digest = hashlib.blake2s(str(tile).encode("ascii"), digest_size=4).digest()
    return int.from_bytes(digest, "big") % 10 == 0


def tile_id(lat, lon):
    y = min(719, math.floor((lat + 90) * 4))
    x = math.floor((lon + 180) * 4) % 1440
    return y * 1440 + x


def read_metadata(path, stats):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = csv.reader(f)
        header = next(rows)
        keys = ("id", "latitude", "longitude", "country", "sequence", "quadtree_10_1000")
        cols = [header.index(key) for key in keys]
        for i, row in enumerate(rows, 1):
            if i % 250000 == 0:
                print(f"Read {i:,} metadata rows", flush=True)
            try:
                ident, y, x, country, seq, label = [row[c] for c in cols]
                lat, lon, cell = float(y), float(x), int(label)
                if not ident.isdecimal() or not 0 < int(ident) < 2**63:
                    raise ValueError
                if not (-90 <= lat <= 90 and -180 <= lon <= 180 and 0 <= cell < CELLS):
                    raise ValueError
                if not seq.strip():
                    raise ValueError
            except (IndexError, ValueError):
                stats["invalid"] += 1
                continue
            tile = tile_id(lat, lon)
            yield int(ident), lat, lon, country.strip(), seq, cell, tile, int(validation_tile(tile))


def build_index(csv_path, target=DB):
    if target.exists():
        with closing(connect(target, readonly=True)) as db:
            check_version(db)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".building")
    # Only a completed database can replace the catalog.
    temp.unlink(missing_ok=True)
    stats = {"invalid": 0}
    print("Indexing the full metadata file once. Images stay in their ZIP archives.", flush=True)
    with closing(connect(temp)) as db:
        db.execute(
            "PRAGMA cache_size=-614400"
        )  # keep the random-ID index in cache during construction
        db.executescript("""
        CREATE TABLE metadata (version TEXT, invalid INTEGER);
        CREATE TABLE labels (
            id INTEGER PRIMARY KEY, lat REAL, lon REAL, country TEXT, seq TEXT,
            cell INTEGER, tile INTEGER, val INTEGER
        );
        CREATE TABLE val_sequences (seq TEXT PRIMARY KEY) WITHOUT ROWID;
        CREATE TABLE shards (
            shard INTEGER PRIMARY KEY, size INTEGER, mtime_ns INTEGER, stats TEXT
        );
        CREATE TABLE samples (
            id INTEGER PRIMARY KEY REFERENCES labels(id), shard INTEGER,
            member TEXT, val INTEGER, digest BLOB UNIQUE, ordinal INTEGER
        );
        CREATE INDEX by_split ON samples(shard, val, ordinal);
        CREATE TABLE rejects (shard INTEGER, member TEXT, reason TEXT);
        """)
        with db:
            db.executemany(
                "INSERT INTO labels VALUES (?,?,?,?,?,?,?,?)", read_metadata(csv_path, stats)
            )
            total = db.execute("SELECT COUNT(*) FROM labels").fetchone()[0]
            if not total:
                raise ValueError("No usable labels found. Check the dataset revision.")
            db.execute("INSERT OR IGNORE INTO val_sequences SELECT seq FROM labels WHERE val=1")
            db.execute("INSERT INTO metadata VALUES (?,?)", (VERSION, stats["invalid"]))
        print(
            f"Indexed {total:,} valid labels. Invalid metadata rows: {stats['invalid']:,}.",
            flush=True,
        )
    temp.replace(target)
