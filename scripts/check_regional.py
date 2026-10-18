"""Optional CPU reproduction of the separate Step 17 Test 04 sequence check."""

from scripts import fit_regional, step17
from ml.inference import engine


def main():
    base, tuned, epoch = engine.models()
    if epoch != 2:
        raise ValueError("Requires the verified epoch 2 layers.")
    src, _, rows = fit_regional.source()
    folder = step17.DEST / "test04"
    print(f"Test 04. Rebuilding four frozen views for {len(rows)} photos on CPU.", flush=True)
    x = fit_regional.encode(src, rows, base, folder)
    result = step17.score(base, tuned, x, 16, True)
    settings = step17.settings("OSV-5M Test 04, 768 new sequences")
    step17.write(folder / settings["calibration"][:16], rows, result, settings)


if __name__ == "__main__":
    main()
