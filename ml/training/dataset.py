"""PyTorch batches streamed from one ZIP at a time, with per-epoch shuffling."""

import random
import zipfile
from contextlib import closing
from io import BytesIO
from itertools import islice

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ml.inference.osv5m import transform as default_transform

from .catalog import CELLS, DB, RAW, check_version, connect, relative


def rows_for(db, shard, val):
    return db.execute(
        """
        SELECT s.id,s.member,l.lat,l.lon,l.cell,l.country
        FROM samples s JOIN labels l ON s.id=l.id
        WHERE s.shard=? AND s.val=? ORDER BY s.ordinal
        """,
        (shard, val),
    ).fetchall()


def read_image(archive, member):
    with Image.open(BytesIO(archive.read(member))) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class GeoDataset(IterableDataset):
    """One sample per indexed image. Use shuffle=False on the outer DataLoader."""

    def __init__(self, split="train", transform=default_transform, seed=42, db_path=DB, raw=RAW):
        super().__init__()
        if split not in ("train", "val"):
            raise ValueError("Only the training and development validation splits are available.")
        self.val = int(split == "val")
        self.transform = transform
        self.seed = seed
        self.epoch = 0
        self.db_path = db_path
        self.raw = raw
        with closing(connect(db_path, readonly=True)) as db:
            check_version(db)
            self.shards = [i for (i,) in db.execute("SELECT shard FROM shards ORDER BY shard")]
            self.count = db.execute(
                "SELECT count(*) FROM samples WHERE val=?", (self.val,)
            ).fetchone()[0]
        if not self.count:
            raise ValueError(f"Empty {split} split. Prepare the first archive.")

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.count

    def __iter__(self):
        shards = list(self.shards)
        if not self.val:
            random.Random(self.seed + self.epoch).shuffle(shards)
        worker = get_worker_info()
        if worker:
            shards = shards[worker.id :: worker.num_workers]
        for shard in shards:
            with closing(connect(self.db_path, readonly=True)) as db:
                rows = rows_for(db, shard, self.val)
            if not self.val:
                random.Random(f"{self.seed}/{self.epoch}/{shard}").shuffle(rows)
            with zipfile.ZipFile(self.raw / relative(shard)) as archive:
                for ident, member, lat, lon, cell, country in rows:
                    try:
                        with read_image(archive, member) as img:
                            pixels = self.transform(img)
                    except (OSError, ValueError, zipfile.BadZipFile) as exc:
                        raise RuntimeError(f"Cannot load {relative(shard)} / {member}") from exc
                    yield {
                        "image": pixels,
                        "cell": cell,
                        "gps": torch.tensor([lat, lon], dtype=torch.float64),
                        "country": country,
                        "image_id": str(ident),
                    }


def check_batches(batch_size=8, batches=2):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for split in ("train", "val"):
        dataset = GeoDataset(split)
        seen = set()
        size = min(batch_size, len(dataset))
        loader = DataLoader(dataset, batch_size=size, num_workers=0)
        for i, batch in enumerate(islice(loader, batches)):
            x, y, gps = batch["image"], batch["cell"], batch["gps"]
            n = len(y)
            if x.shape != (n, 3, 224, 224) or gps.shape != (n, 2) or y.dtype != torch.long:
                raise ValueError("Unexpected tensor dimensions or label type.")
            if not (
                torch.isfinite(x).all()
                and torch.isfinite(gps).all()
                and ((y >= 0) & (y < CELLS)).all()
                and (gps.abs() <= torch.tensor([90, 180])).all()
            ):
                raise ValueError("Invalid pixels, geocell label or GPS coordinates.")
            if i == 0:
                print(
                    f"{split}: images {list(x.shape)}, cell {list(y.shape)}, GPS {list(gps.shape)}"
                )
            seen.update(batch["image_id"])
        if len(seen) != min(len(dataset), size * batches):
            raise ValueError("Missing or duplicate samples in checked batches.")
        print(f"{split}: loaded {len(seen)} distinct images.")
    print("GeoAI dataset check passed.")


def check_model():
    """Exercise a real forward pass and a geocell loss, without updating weights."""
    from ml.inference.osv5m import get_model
    from ml.inference.weights import WEIGHTS

    if not WEIGHTS.exists():
        raise ValueError("Run python -m scripts.setup_model first or omit --model.")
    model = get_model()
    batch = next(iter(DataLoader(GeoDataset("train"), batch_size=2, num_workers=0)))
    with torch.inference_mode():
        logits, offsets = model(batch["image"])
        size = len(batch["cell"])
        loss = torch.nn.functional.cross_entropy(logits, batch["cell"])
        if (
            logits.shape != (size, CELLS)
            or offsets.shape != (size, 2 * CELLS)
            or not torch.isfinite(loss)
            or not torch.isfinite(offsets).all()
        ):
            raise ValueError("Unexpected model outputs. Check the checkpoint and dataset.")
    print(
        f"GeoAI model check passed. {size} real images, {CELLS:,} cells, finite loss. Weights unchanged."
    )
