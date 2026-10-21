# Training and evaluation

The pretrained OSV-5M encoder maps a photo to a 1,024-dimensional vector. The first training run freezes that encoder and fits the location heads. Later experiments reuse the embeddings to compare crops, geographic voting rules and reference sets.

The local catalog indexed 4,894,684 metadata rows. Archive 00 supplied 43,775 training photos and 5,319 validation photos after exclusions. The five-shard retrieval experiment used 219,349 training references. Meridian's separate 8,604-example reference set is described in the [benchmark](benchmark/README.md). These counts measure different stages of the pipeline.

## Small run

Set up the [base model](../README.md) first. Use a dedicated checkout for experiments if you already have a working demo. Set `GEOAI_DATA` before running any dataset commands if the archives should live outside this directory.

```powershell
uv run --locked --extra ml python -m scripts.dataset plan --shards 1
uv run --locked --extra ml python -m scripts.dataset prepare --shards 1
uv run --locked --extra ml python -m scripts.dataset check --model
uv run --locked --extra ml python -m scripts.train smoke
uv run --locked --extra ml python -m scripts.train pilot
```

The plan reports download size and disk space. Preparation builds a SQLite catalog, rejects duplicate or invalid photos and excludes training sequences that cross the validation boundary. Each archive stays compressed. The smoke run uses 32 training and 16 validation images. It does not replace the Explorer weights.

## Accelerated archive run

```powershell
uv run --locked --extra ml python -m scripts.benchmark
uv run --locked --extra ml python -m scripts.accelerate
uv run --locked --extra ml python -m scripts.train archive --accelerated --features-only
uv run --locked --extra ml python -m scripts.train archive --accelerated
```

Acceleration compares cell assignments and pin movements with PyTorch. A small change in the embedding can switch the winning cell on a close prediction. Use a qualified device for the accelerated pipeline. For a CPU-only training run, use `python -m scripts.train archive` in the ML environment. Several later experiments require the accelerated run ID.

## From a completed archive run to fitted heads

Use the 20-character folder name in the accelerated training report path as `$run`. The commands below assume the archive run saved a winning checkpoint. Evaluation downloads Test 04 on first use. Review the storage plan before expanding beyond archive 00.

```powershell
$run = "YOUR_ARCHIVE_RUN_ID"
uv run --locked --extra ml python -m scripts.evaluate --run $run
uv run --locked --extra ml python -m scripts.retrieve evaluate --run $run
uv run --locked --extra ml --extra ocr python -m scripts.multiview evaluate --run $run --remainder --limit 2048
uv run --locked --extra ml python -m scripts.scale plan --run $run --shards 5
uv run --locked --extra ml python -m scripts.scale expand --run $run --shards 5
uv run --locked --extra ml python -m scripts.scale evaluate --run $run --shards 5
uv run --locked --extra ml python -m scripts.refine check --run $run
uv run --locked --extra ml python -m scripts.refine train --run $run
uv run --locked --extra ml python -m scripts.engine verify --run $run
```

The export step checks predictions against the saved validation report before writing `artifacts/step11/verified.pt`. Training a new head alone does not recreate the reference banks. The fitted reference experiments expect the matching epoch, corpus and partitions. Use the import command in the README to reproduce the demo.

## Replay a local benchmark

The numbered commands preserve compatibility with earlier artifact directories. A complete replay needs the original data catalog, training partitions, test archives, verified heads and evaluation caches. These files stay on the training machine.

| Command module | Purpose |
| --- | --- |
| `scripts.final_eval` | Check the Test 00 exclusions and evaluate the original and tuned heads |
| `scripts.combine` | Cache the four views for each Test 00 query |
| `scripts.step17` through `scripts.step20` | Compare regional, ensemble, Atlas and Compass predictions |
| `scripts.step21 evaluate` | Reuse the cached views for the Meridian comparison |
| `scripts.step21 local` | Check the five shards and build a temporary search index |
| `scripts.step21 deep` | Resume additional view encoding for Deep scan |

For example, run `uv run --locked --extra ml python -m scripts.step21 evaluate` after the Step 16 cache exists. Each run checks the input fingerprints before reuse. For the separate 320-photo comparison use `scripts.check_meridian`. For fitting code, see [the sequence split and voter training loop](../scripts/fit_meridian.py).
