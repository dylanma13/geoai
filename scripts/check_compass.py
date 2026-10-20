"""Reproduce the 320-photo Test 04 comparison on CPU without changing the demo."""

from ml.inference import engine
from scripts import combine, accuracy, fit_compass, fit_regional, step20


def main():
    base, tuned, epoch = engine.models()
    if epoch != 2:
        raise ValueError("Verified epoch 2 weights required.")
    archive, _, _, _, rows = fit_compass.partitions()
    folder = step20.DEST / "test04"
    x = fit_regional.encode(archive, rows, base, folder / "views")
    cfg = step20.settings("Test 04", accuracy.id_hash(rows))
    step20.write(folder / combine.stamp(cfg)[:16], rows, step20.score(base, tuned, x), cfg)


if __name__ == "__main__":
    main()
