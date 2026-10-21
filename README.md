# GeoAI

GeoAI estimates where an outdoor photo was taken. Drop a JPEG, PNG or WebP onto the globe to see the leading estimate, check other plausible locations and compare the guesses from different crops. All inference runs on the local machine.

## Run Explorer

Use Python 3.12 with [uv](https://docs.astral.sh/uv/). Run these commands from the repository root.

```sh
uv sync --locked --extra ml
uv run --locked --extra ml python -m scripts.setup_model
uv run --locked --extra ml uvicorn backend.app.explorer:app --host 127.0.0.1 --port 8012
```

Open [localhost on port 8012](http://127.0.0.1:8012). The setup command downloads the 1.30 GB OSV-5M checkpoint once, verifies its SHA-256 digest and runs a CPU smoke test. You can use your own photos without any training archives. The sample picker appears when the optional Test 04 archive is available.

A fresh clone runs **Balanced** and **Original**. The enhanced models use an additional set of fitted layers and reference vectors. Those stay outside Git.

## Use a fitted model set

Stop the server first. Pass the root of a previous Step 21 installation or an extracted model pack to the importer. The folder must contain both `ml/inference` and `artifacts/step11`.

```powershell
uv run --locked --extra ml python -m scripts.import_models "..\GeoAI-Fitted-Models"
uv run --locked --extra ml python -m scripts.import_models
```

The importer checks the eight files listed in [the manifest](scripts/model_files.json), skips matching files and refuses to replace different ones. Restart Explorer with the same server command. Compass becomes the default. Open [Meridian](http://127.0.0.1:8012/?model=meridian) to select it directly. Turn on the extra views in Analysis settings before choosing a photo to enable Deep scan.

## Results

The recurring OSV-5M Test 00 benchmark covers 4,096 images from 4,096 camera sequences. Higher GeoScore is better, with a maximum of 5,000.

| Method | GeoScore | Median error | Within 25 km | Within 200 km | Over 2,500 km |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced | 3,864.52 | 92.82 km | 25.24% | 61.57% | 440 |
| Compass | 4,286.16 | 42.99 km | 35.86% | 75.85% | 235 |
| Meridian | 4,302.82 | 41.71 km | 37.74% | 76.22% | 235 |

Meridian gained 16.66 points over Compass. The paired 95% interval spans −3.18 to +34.92, so Compass remains the default. Images from contributors absent from the reference set were substantially harder. See [benchmark details](docs/benchmark/README.md) for that breakdown and the smaller Test 04 comparison.

## How a prediction works

1. [Explorer](backend/app/explorer.py) accepts one image. The server checks dimensions and content, applies orientation and passes RGB pixels to the model. Uploads stay in memory.
2. The [encoder](ml/inference/osv5m.py) processes the center, zoom and two edge crops together. Its location heads predict scores for 11,399 geographic cells and offsets within cells.
3. [Balanced](ml/inference/balanced.py) combines evidence across crops. With the fitted files installed, [Meridian](ml/inference/meridian.py) also compares the image with 8,604 reference examples and scores the geographic agreement of the matches.
4. The [inference engine](ml/inference/engine.py) chooses geographically distinct alternatives. Nearby place names label the pins. Distance to the nearest named place is different from prediction error. To measure error, open Compare and enter the known coordinates after inference.

## Optional scene analysis

For the local sign reader and YOLOX street detector, run the following before starting Explorer. Detection and language clues appear under Scene details. They do not change the main prediction.

```sh
uv run --locked --extra ml --extra ocr python -m scripts.objects setup
uv run --locked --extra ml --extra ocr python -m scripts.ocr check
uv run --locked --extra ml --extra ocr uvicorn backend.app.explorer:app --host 127.0.0.1 --port 8012
```

## Development

```sh
uv run --locked --extra ml python -m unittest discover -s backend/tests
uv run --locked --extra ml python -m unittest discover -s ml/training/tests
```

Tests that require fitted reference files skip on a basic installation. See [training and evaluation](docs/training.md) for dataset preparation, cached features and experiment commands.

The optional Next.js client in `frontend/` uses `backend.app.main:app` on port 8000. Explorer serves its own UI and needs no Node toolchain.

## Credits

- Guillaume Astruc and colleagues, [OpenStreetView-5M, CVPR 2024](https://osv5m.github.io/). [Pretrained weights and configuration](https://huggingface.co/osv5m/baseline/tree/71548b90ac4a1aa7c37839841f411a06da82b1a6) and [reference implementation](https://github.com/gastruc/osv5m). MIT notice in third_party/OSV5M-LICENSE.txt. The downloader pins the revision and the original file hash.
- [Natural Earth](https://www.naturalearthdata.com/), public domain. The map and place index derive from [110m Admin 0 Countries](https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_110m_admin_0_countries.geojson) and [10m Populated Places Simple](https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_10m_populated_places_simple.geojson).
- Optional scene analysis uses [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), [RapidOCR](https://github.com/RapidAI/RapidOCR) and [Lingua](https://github.com/pemistahl/lingua-py).
