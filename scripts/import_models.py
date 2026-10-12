"""Import the optional fitted models from another GeoAI checkout."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
FILES = json.loads(Path(__file__).with_name("model_files.json").read_text(encoding="utf-8"))


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected file contents at {path}")


def install(source: Path, root: Path = ROOT) -> int:
    pending = []
    # Validate the complete set before exposing a new checkpoint to the server.
    with TemporaryDirectory(dir=root) as tmp:
        for name, checksum in FILES.items():
            target = root / name
            if target.exists():
                verify(target, checksum)
                continue
            staged = Path(tmp) / name
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, staged)
            verify(staged, checksum)
            pending.append((staged, target))

        for staged, target in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.replace(target)
    return len(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, nargs="?", help="Project root containing the fitted files"
    )
    args = parser.parse_args()
    try:
        if args.source is None:
            for name, checksum in FILES.items():
                verify(ROOT / name, checksum)
            print("All fitted models verified.")
        else:
            count = install(args.source.expanduser().resolve())
            print(f"Installed {count} files. Restart Explorer to load the models.")
    except (ValueError, OSError) as error:
        raise SystemExit(f"Model import stopped. {error}") from error


if __name__ == "__main__":
    main()
