"""Run with uv run --locked --extra ml python -m scripts.dataset --help"""

import argparse
import http.client
import sqlite3
import zipfile

from ml.training.catalog import DB, NUM_SHARDS
from ml.training.download import plan
from ml.training.prepare import prepare, audit
from ml.training.report import summary, preview


def main():
    parser = argparse.ArgumentParser(description="Prepare the OSV-5M training split incrementally.")
    commands = parser.add_subparsers(dest="action", required=True)
    for name, help_text in [
        ("plan", "Estimate the download and check free space without downloading."),
        ("prepare", "Download, verify and index a cumulative number of archives."),
    ]:
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument(
            "--shards", type=int, default=1, help=f"Target total, 1 to {NUM_SHARDS}. Default 1."
        )
    commands.add_parser("status", help="Summarize all indexed photos.")
    commands.add_parser("preview", help="Build a small offline HTML preview from real images.")
    commands.add_parser(
        "audit", help="Verify every indexed ZIP hash, SQLite integrity and split assignments."
    )
    check = commands.add_parser("check", help="Load real PyTorch batches from both splits.")
    check.add_argument("--batch-size", type=int, default=8)
    check.add_argument("--batches", type=int, default=2)
    check.add_argument(
        "--model", action="store_true", help="Also check two photos against the Step 2 weights."
    )
    args = parser.parse_args()
    if args.action == "plan":
        if not plan(args.shards):
            raise ValueError("Free space is below the estimated requirement.")
    elif args.action == "prepare":
        prepare(args.shards)
        summary(write=True)
    elif not DB.is_file():
        raise ValueError("No catalog here. Run prepare --shards 1 first.")
    elif args.action == "status":
        summary()
    elif args.action == "preview":
        preview()
    elif args.action == "audit":
        audit()
    elif args.action == "check":
        if not (1 <= args.batch_size <= 64 and args.batches >= 1):
            raise ValueError("Use a batch size from 1 to 64 and a positive number of batches.")
        from ml.training.dataset import check_batches

        check_batches(args.batch_size, args.batches)
        if args.model:
            from ml.training.dataset import check_model

            check_model()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Stopped. Rerun the same command to continue.")
    except (
        OSError,
        ValueError,
        sqlite3.Error,
        http.client.IncompleteRead,
        zipfile.BadZipFile,
    ) as exc:
        raise SystemExit(f"Dataset step stopped. {exc}") from exc
