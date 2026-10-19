"""Reproduce the 384-photo Test 04 comparison on CPU without changing the demo."""

from ml.inference import engine
from scripts import combine, accuracy, fit_atlas, fit_regional, step19


def main():
    base, tuned, epoch = engine.models()
    if epoch != 2:
        raise ValueError("Verified epoch 2 weights required.")
    archive, _, _, _, rows = fit_atlas.partitions()
    folder = step19.DEST / "test04"
    x = fit_regional.encode(archive, rows, base, folder / "views")
    cfg = step19.settings("Test 04", accuracy.id_hash(rows))
    step19.write(folder / combine.stamp(cfg)[:16], rows, step19.score(base, tuned, x), cfg)


if __name__ == "__main__":
    main()
