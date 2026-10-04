"""Join archived JPEGs to labels by numeric image ID, without extraction."""

import hashlib
import json
import sqlite3
import zipfile
from collections import Counter
from contextlib import closing, contextmanager
from io import BytesIO
from pathlib import PurePosixPath

from PIL import Image

from .catalog import DB, RAW, PROCESSED, build_index, check_version, connect, relative
from .download import fetch, plan, verify


@contextmanager
def writer():
    # OS-managed SQLite lock releases even after Ctrl+C or a crash.
    PROCESSED.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(PROCESSED / "writer.lock", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise ValueError(
                "Another preparation process is active. Use just one at a time."
            ) from exc
        yield


def register(db, number, path):
    counts = Counter()
    stat = path.stat()

    def reject(name, reason):
        counts[reason] += 1
        db.execute("INSERT INTO rejects VALUES (?,?,?)", (number, name, reason))

    with db, zipfile.ZipFile(path) as archive:
        names = Counter(item.filename for item in archive.infolist() if not item.is_dir())
        for i, item in enumerate(archive.infolist()):
            if item.is_dir():
                continue
            name = item.filename
            p = PurePosixPath(name)
            if p.suffix.lower() not in (".jpg", ".jpeg") or not p.stem.isdecimal():
                reject(name, "unexpected_member")
                continue
            if names[name] > 1 or len(p.stem) > 18:
                reject(name, "ambiguous_member")
                continue
            ident = int(p.stem)
            row = db.execute(
                """
                SELECT val, EXISTS(SELECT 1 FROM val_sequences v WHERE v.seq=l.seq)
                FROM labels l WHERE id=?""",
                (ident,),
            ).fetchone()
            if not row:
                reject(name, "no_valid_label")
                continue
            val, touches_validation = row
            if not val and touches_validation:
                reject(name, "shared_sequence")
                continue
            if not 0 < item.file_size <= 24 * 1024 * 1024:
                reject(name, "size_limit")
                continue
            blob = archive.read(item)  # zipfile checks CRC while reading.
            try:
                with Image.open(BytesIO(blob), formats=("JPEG",)) as img:
                    if (
                        max(img.size) > 12000
                        or min(img.size) < 32
                        or b"\xff\xd9" not in blob[-4096:]
                    ):
                        raise ValueError
                    img.verify()
            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
                reject(name, "bad_jpeg")
                continue
            digest = hashlib.blake2b(blob, digest_size=16).digest()
            added = db.execute(
                "INSERT OR IGNORE INTO samples VALUES (?,?,?,?,?,?)",
                (ident, number, name, val, digest, i),
            ).rowcount
            if not added:
                reject(name, "duplicate_id_or_bytes")
                continue
            counts["val" if val else "train"] += 1
            if i % 10000 == 0:
                print(f"Archive {number:02}: checked {i:,} members", flush=True)
        if not counts["train"] + counts["val"]:
            raise ValueError(f"No usable images in {path.name}. Check metadata and image IDs.")
        db.execute(
            "INSERT INTO shards VALUES (?,?,?,?)",
            (number, stat.st_size, stat.st_mtime_ns, json.dumps(counts)),
        )
    print(f"Archive {number:02} ready: {dict(counts)}", flush=True)


def prepare(shards):
    with writer():
        if not plan(shards):
            raise ValueError("Free more disk space or choose fewer archives.")
        if not DB.is_file():
            build_index(fetch("train.csv"))
        with closing(connect()) as db:
            check_version(db)
            db.execute("PRAGMA cache_size=-524288")
            for number in range(shards):
                name = relative(number)
                row = db.execute(
                    "SELECT size,mtime_ns FROM shards WHERE shard=?", (number,)
                ).fetchone()
                path = RAW / name
                if row and path.is_file() and row == (path.stat().st_size, path.stat().st_mtime_ns):
                    print(f"Archive {number:02} already indexed.")
                    continue
                path = fetch(name)
                if row:
                    with db:
                        db.execute(
                            "UPDATE shards SET mtime_ns=? WHERE shard=?",
                            (path.stat().st_mtime_ns, number),
                        )
                else:
                    register(db, number, path)


def audit():
    with closing(connect(DB, readonly=True)) as db:
        check_version(db)
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("SQLite integrity check failed.")
        if not db.execute("SELECT 1 FROM shards").fetchone():
            raise ValueError("Prepare at least one archive first.")
        for (number,) in db.execute("SELECT shard FROM shards ORDER BY shard"):
            name = relative(number)
            print(f"Verifying {name}", flush=True)
            verify(RAW / name, name)
        if db.execute("""SELECT 1 FROM samples s LEFT JOIN labels l ON s.id=l.id
                        WHERE l.id IS NULL OR s.val<>l.val OR
                        (s.val=0 AND EXISTS(SELECT 1 FROM val_sequences v WHERE v.seq=l.seq)) LIMIT 1""").fetchone():
            raise ValueError("Image-label or split mismatch.")
    print("Archive hashes, catalog and split membership passed.")
