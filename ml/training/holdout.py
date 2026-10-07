"""Isolated OSV-5M evaluation source. Never register a test image in the training catalog."""

from collections import Counter
from contextlib import closing
from hashlib import blake2b, file_digest
from http.client import IncompleteRead
from pathlib import PurePosixPath
from time import sleep
import zipfile

from .catalog import RAW, REVISION, connect, check_version, read_metadata
from .download import BASE, part_path, transfer

ARCHIVE = "images/test/04.zip"
FILES = {
    "test.csv": (116469997, "50c1226ece0cf2dd22f1047b495c18fdae61fba5626345967e6afce3390fadfc"),
    ARCHIVE: (453288134, "d02a400185f093369480905abb0fa040bac4ce0240c20d7e294faa4b95bb01c1"),
}


def fetch(name):
    if REVISION != "cff33609b56b54d8743b7ee7a416eb8433e9a681":
        raise ValueError("Unexpected OSV-5M revision.")
    size, expected = FILES[name]
    dest = RAW / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    path = dest if dest.exists() else part_path(dest)
    if path != dest:
        for attempt in range(4):
            try:
                transfer(BASE + name, path, size)
                break
            except (OSError, IncompleteRead):
                if attempt == 3:
                    raise
                sleep(2 ** (attempt + 1))
    print(f"Verifying {name} ...", flush=True)
    with path.open("rb") as src:
        if path.stat().st_size != size or file_digest(src, "sha256").hexdigest() != expected:
            raise ValueError(f"Verification failed. Move {path} aside and retry.")
    if path != dest:
        path.replace(dest)
    return dest


def training_keys():
    with closing(connect(readonly=True)) as db:
        check_version(db)
        records = db.execute(
            "SELECT s.id, l.seq, s.digest FROM samples s JOIN labels l ON s.id=l.id WHERE s.shard=0"
        ).fetchall()
    if not records:
        raise ValueError("Archive 00 is missing from the training catalog.")
    return tuple(map(set, zip(*records)))


def select_rows(metadata, path, training):
    """Screen against train AND validation examples from archive 00 before encoding."""
    train_ids, train_sequences, train_bytes = training
    reasons = Counter()
    chosen, seen = [], set()
    with zipfile.ZipFile(path) as z:
        members = {}
        for item in z.infolist():
            if item.is_dir():
                continue
            p = PurePosixPath(item.filename)
            if p.suffix.lower() not in (".jpg", ".jpeg") or not p.stem.isdecimal():
                raise ValueError(f"Unexpected archive member {p}")
            ident = int(p.stem)
            if ident in members or not 0 < item.file_size <= 24 * 1024 * 1024:
                raise ValueError(f"Duplicate ID or invalid file size for {p}")
            members[ident] = item
        labels = {}
        for row in read_metadata(metadata, {"invalid": 0}):
            if row[0] in members:
                if row[0] in labels:
                    raise ValueError(f"Duplicate label {row[0]}")
                labels[row[0]] = row
        if len(labels) != len(members):
            raise ValueError("Test metadata does not match the archive.")
        for ident, item in members.items():
            _, lat, lon, country, seq, cell, _, _ = labels[ident]
            if ident in train_ids:
                reasons["same_id"] += 1
                continue
            if seq in train_sequences:
                reasons["same_sequence"] += 1
                continue
            digest = blake2b(z.read(item), digest_size=16).digest()
            if digest in train_bytes or digest in seen:
                reasons["duplicate_bytes"] += 1
                continue
            seen.add(digest)
            chosen.append((ident, item.filename, lat, lon, cell, country, seq))
    if not chosen:
        raise ValueError("No eligible test photos.")
    return chosen, dict(reasons)
