"""Reproduce the 320-photo Test 04 comparison on CPU without changing the demo."""

from ml.inference import engine, meridian
from scripts import combine, accuracy, fit_compass, fit_regional, step21


def main():
    base, tuned, epoch = engine.models()
    if epoch != 2:
        raise ValueError("Verified epoch 2 weights required.")
    archive, _, _, _, rows = fit_compass.partitions()
    folder = step21.DEST / "test04"
    x = fit_regional.encode(archive, rows, base, folder / "views")
    cfg = step21.settings("Test 04", accuracy.id_hash(rows))
    extra = step21.cached_extras(
        base,
        archive,
        rows,
        folder / "extra" / combine.stamp(cfg)[:16],
        meridian.settings()[0]["views"],
    )
    step21.write(
        folder / combine.stamp(cfg)[:16], rows, step21.score(base, tuned, x, extra=extra), cfg
    )


if __name__ == "__main__":
    main()
