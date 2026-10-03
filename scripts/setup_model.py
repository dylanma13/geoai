"""Run with python -m scripts.setup_model from the repository root."""

from time import perf_counter
from PIL import Image

from ml.inference.weights import download, ModelError


def main():
    try:
        download()
    except (ModelError, OSError) as exc:
        raise SystemExit(f"Model setup stopped. {exc}\nRun the same command to retry.") from exc
    print("Loading model for a CPU smoke test ...", flush=True)
    from ml.inference.osv5m import get_model

    model = get_model()
    start = perf_counter()
    result = model.predict(Image.new("RGB", (448, 300), (120, 150, 180)))
    if len(result) != 3 or not all(-90 <= lat <= 90 and -180 <= lon <= 180 for lat, lon in result):
        raise SystemExit("Invalid coordinates in the test.")
    print(f"GeoAI model ready. Test inference took {perf_counter() - start:.2f} s.")
    print("This synthetic input tests execution only. No photos or dataset required.")


if __name__ == "__main__":
    main()
