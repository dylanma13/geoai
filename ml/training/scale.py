"""Reference-only feature stores and exact, bounded-block visual search."""

from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from hashlib import blake2b, sha256
import sqlite3
import time
import zipfile

import numpy as np
import torch

from ml.inference.osv5m import transform
from ml.retrieval import PARAMETERS, normalized
from .dataset import read_image
from .catalog import RAW, connect, check_version, read_metadata
from .features import CACHE_VERSION
from . import holdout


@dataclass
class Exclusions:
    ids: set
    sequences: set
    digests: set


def exclusions():
    """Keep all known test IDs and sequences, and exact Test 04 image bytes, out of search."""
    ids, sequences, digests = set(), set(), set()
    for ident, _, _, _, seq, *_ in read_metadata(RAW / "test.csv", {"invalid": 0}):
        ids.add(ident)
        sequences.add(seq)
    with zipfile.ZipFile(RAW / holdout.ARCHIVE) as z:
        for item in z.infolist():
            if not item.is_dir():
                digests.add(blake2b(z.read(item), digest_size=16).digest())
    return Exclusions(ids, sequences, digests)


def training_rows(db, number, exclude):
    check_version(db)
    if not db.execute("SELECT 1 FROM shards WHERE shard=?", (number,)).fetchone():
        raise ValueError(f"Archive {number:02} is not registered. Run expand first.")
    rows, rejected = [], Counter()
    sql = """SELECT s.id,s.member,l.lat,l.lon,l.seq,s.digest,s.val,l.val,l.country,l.cell
             FROM samples s LEFT JOIN labels l USING(id) WHERE s.shard=? ORDER BY s.ordinal"""
    for ident, member, lat, lon, seq, digest, val, flag, code, cell in db.execute(sql, (number,)):
        if val != flag or not seq or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("Invalid catalog record or inconsistent split.")
        if val:
            rejected["validation"] += 1
        elif ident in exclude.ids:
            rejected["test_id"] += 1
        elif seq in exclude.sequences:
            rejected["test_sequence"] += 1
        elif digest in exclude.digests:
            rejected["test_bytes"] += 1
        else:
            rows.append((ident, member, lat, lon, seq, digest, code, cell))
    if not rows:
        raise ValueError(f"Archive {number:02} has no usable references.")
    return rows, dict(rejected)


def identity(run, number, rows):
    h = sha256(repr(("references-v1", CACHE_VERSION, run, number, len(rows))).encode())
    for row in rows:
        h.update(repr(row).encode())
    return h.hexdigest()


def validate(vectors, count):
    if (
        vectors.shape != (count, 1024)
        or not torch.isfinite(vectors).all()
        or (vectors.norm(dim=1) < 1e-8).any()
    ):
        raise ValueError("Invalid reference embeddings.")
    return vectors


def stored(path, key, count):
    if not path.is_file():
        raise ValueError(f"Missing {path.name}. Run expand for this archive count.")
    with closing(connect(path, readonly=True)) as db:
        if db.execute("SELECT source FROM metadata").fetchall() != [(key,)]:
            raise ValueError(f"Different image list or encoder in {path.name}.")
        x = torch.empty(count, 1024, dtype=torch.float32)
        pos = 0
        for start, n, blob, checksum in db.execute(
            "SELECT start,n,vec,checksum FROM blocks ORDER BY start"
        ):
            if (
                start != pos
                or n <= 0
                or pos + n > count
                or len(blob) != 4096 * n
                or sha256(blob).digest() != checksum
            ):
                raise ValueError(f"Corrupt reference block in {path.name}.")
            x[pos : pos + n] = torch.from_numpy(
                np.frombuffer(blob, dtype="<f4").copy().reshape(n, 1024)
            )
            pos += n
    if pos != count:
        raise ValueError(f"Incomplete {path.name}. Resume with expand.")
    return validate(x, count)


@torch.inference_mode()
def encode(path, key, rows, archive_path, encoder, chunk=16):
    """A committed block includes its checksum and all vectors. Verify on resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
          CREATE TABLE IF NOT EXISTS metadata(source TEXT PRIMARY KEY);
          CREATE TABLE IF NOT EXISTS blocks(start INTEGER PRIMARY KEY,n INTEGER,vec BLOB,checksum BLOB);
        """)
        source = db.execute("SELECT source FROM metadata").fetchall()
        if not source:
            with db:
                db.execute("INSERT INTO metadata VALUES (?)", (key,))
        elif source != [(key,)]:
            raise ValueError(
                f"Reference cache mismatch in {path.name}. Preserve it separately before rebuilding."
            )
        pos = 0
        for start, n, data, digest in db.execute(
            "SELECT start,n,vec,checksum FROM blocks ORDER BY start"
        ):
            if (
                start != pos
                or n <= 0
                or pos + n > len(rows)
                or len(data) != 4096 * n
                or sha256(data).digest() != digest
            ):
                raise ValueError(f"Failed block verification in {path.name}.")
            pos += n
        print(
            f"{archive_path.name} | {pos:,}/{len(rows):,} training vectors already stored",
            flush=True,
        )
        if pos == len(rows):
            return
        t = time.monotonic()
        with zipfile.ZipFile(archive_path) as z:
            for i in range(pos, len(rows), chunk):
                batch = rows[i : i + chunk]
                pixels = []
                for r in batch:
                    with read_image(z, r[1]) as im:
                        pixels.append(transform(im))
                v = validate(encoder.encode(torch.stack(pixels)).cpu().float(), len(batch))
                blob = v.numpy().astype("<f4", copy=False).tobytes()
                with db:
                    db.execute(
                        "INSERT INTO blocks VALUES (?,?,?,?)",
                        (i, len(batch), blob, sha256(blob).digest()),
                    )
                done = i + len(batch)
                if i == pos or done == len(rows) or (done - pos) % 512 < chunk:
                    rate = (done - pos) / max(1e-6, time.monotonic() - t)
                    print(
                        f"{archive_path.name} | {done:,}/{len(rows):,} | {rate:.2f} photos/s | "
                        f"{(len(rows) - done) / rate / 60:.1f} min left in archive",
                        flush=True,
                    )


@dataclass
class Candidates:
    scores: torch.Tensor
    ids: torch.Tensor
    seq: torch.Tensor
    gps: torch.Tensor


def merge(prev, new):
    """Keep the exact global top 64 after each archive, before removing sequence repeats."""
    if prev is None:
        return new
    scores = torch.cat((prev.scores, new.scores), 1)
    best, indices = scores.topk(min(scores.shape[1], PARAMETERS["shortlist"]), dim=1)
    batch = torch.arange(len(best))[:, None]

    def take(a, b):
        return torch.cat((a, b), 1)[batch, indices]

    return Candidates(
        best, take(prev.ids, new.ids), take(prev.seq, new.seq), take(prev.gps, new.gps)
    )


@torch.inference_mode()
def search_blocks(queries, center, blocks, batch_size=96):
    """Stream one ZIP's matrix at a time. Memory stays bounded for larger collections."""
    q = normalized(queries - center)
    result = None
    sequence_codes = {}
    for vectors, rows in blocks:
        if len(vectors) != len(rows) or not len(rows):
            raise ValueError("Mismatched reference vectors and rows.")
        mat = normalized(vectors - center)
        ids = torch.tensor([r[0] for r in rows], dtype=torch.long)
        gps = torch.tensor([r[2:4] for r in rows], dtype=torch.float64)
        seq = torch.tensor([sequence_codes.setdefault(r[4], len(sequence_codes)) for r in rows])
        top, idx = [], []
        for part in q.split(batch_size):
            sim = part @ mat.T
            values, positions = sim.topk(min(len(mat), PARAMETERS["shortlist"]), dim=1)
            top.append(values)
            idx.append(positions)
            del sim
        idx = torch.cat(idx)
        result = merge(result, Candidates(torch.cat(top), ids[idx], seq[idx], gps[idx]))
        del vectors, mat, rows
    if result is None or result.scores.shape[1] < 2:
        raise ValueError("At least two reference images are required.")
    return result


def neighbors(candidates):
    groups = candidates.seq
    duplicate = (groups[:, :, None] == groups[:, None, :]).tril(-1).any(2)
    values, idx = candidates.scores.masked_fill(duplicate, -torch.inf).topk(
        min(groups.shape[1], PARAMETERS["neighbors"]), dim=1
    )
    weight = (values / PARAMETERS["temperature"]).softmax(1)
    batch = torch.arange(len(values))[:, None]
    return candidates.gps[batch, idx], weight
