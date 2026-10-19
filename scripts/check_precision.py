"""Repeat the independent Step 18 five-view check using the existing local Test 04 ZIP."""

import random
from zipfile import ZipFile

import torch

from ml.inference import detail, engine
from ml.training import catalog, holdout
from ml.training.dataset import read_image
from scripts import accuracy, combine, fit_regional, step18


def source():
    archive, _, _ = fit_regional.source()
    pool, _ = holdout.select_rows(catalog.RAW / "test.csv", archive, (set(), set(), set()))
    random.Random(600).shuffle(pool)
    skip = {r[6] for r in pool[:512]}
    earlier = [r for r in pool[512:] if r[6] not in skip][:2048]
    skip.update(r[6] for r in earlier)
    distinct = []
    for row in pool[512:]:
        if row[6] not in skip:
            distinct.append(row)
            skip.add(row[6])
    random.Random(150031).shuffle(distinct)
    rows = distinct[4864:5376]
    if accuracy.id_hash(rows) != "c5fcb778ba7255a69003f126bc0fec09ab48b925f9ac89463670438bda7412e4":
        raise ValueError("Step 18 sample mismatch.")
    return archive, rows


@torch.inference_mode()
def main():
    base, tuned, epoch = engine.models()
    if not tuned or epoch != 2:
        raise ValueError("Verified epoch 2 layers required.")
    archive, rows = source()
    dest = step18.DEST / "test04"
    x = fit_regional.encode(archive, rows, base, dest / "views")
    extra = torch.empty(len(rows), 1024)
    with ZipFile(archive) as z:
        for offset in range(0, len(rows), 8):
            photos = []
            for row in rows[offset : offset + 8]:
                with read_image(z, row[1]) as image:
                    photos.append(detail.detail_tensor(image))
            for shape in sorted({v.shape for v in photos}):
                idx = [i for i, v in enumerate(photos) if v.shape == shape]
                extra[[offset + i for i in idx]] = detail.detail_encode(
                    base, torch.stack([photos[i] for i in idx])
                )
            if (offset + 8) % 32 == 0:
                print(f"Detail {offset + 8}/{len(rows)}", flush=True)
    config = step18.settings("Test 04", accuracy.id_hash(rows), True)
    step18.write(
        dest / combine.stamp(config)[:16], rows, step18.score(base, tuned, x, extra), config
    )


if __name__ == "__main__":
    main()
