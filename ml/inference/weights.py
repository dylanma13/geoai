"""One public, revision-pinned OSV-5M checkpoint. No account or API token needed."""

import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

WEIGHTS = Path(__file__).resolve().parents[2] / "models/osv5m/pytorch_model.bin"
REVISION = "71548b90ac4a1aa7c37839841f411a06da82b1a6"
URL = f"https://huggingface.co/osv5m/baseline/resolve/{REVISION}/pytorch_model.bin"
SIZE = 1_296_328_405
DIGEST = "5fe92c356befa4a42e1c4daee8814aa3ee8e96a84028fd8d40c3a4fd27ffd7e1"


class ModelError(RuntimeError):
    pass


def verify(path: Path):
    if not path.is_file() or path.stat().st_size != SIZE:
        raise ModelError("Model missing or incomplete. Run the model setup command.")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ModelError(f"Checksum mismatch. Move {path.name} aside and retry setup.")


def download(target=WEIGHTS):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        verify(target)
        print("Existing model verified.")
        return
    part = target.with_suffix(".bin.part")
    start = part.stat().st_size if part.exists() else 0
    if start > SIZE:
        raise ModelError(f"Unexpected file size. Move {part.name} aside and retry.")
    if start < SIZE:
        request = Request(URL, headers={"Range": f"bytes={start}-"} if start else {})
        with urlopen(request, timeout=120) as response:
            if response.status == 200:
                start = 0  # Some servers respond with the whole file even for a range.
            elif response.status != 206 or not response.headers.get("Content-Range", "").startswith(
                f"bytes {start}-"
            ):
                raise ModelError("Unexpected download response. Please retry.")
            with part.open("ab" if start else "wb") as f:
                while block := response.read(4 * 1024**2):
                    if f.tell() + len(block) > SIZE:
                        raise ModelError(
                            "Unexpected download size. Stopped before loading weights."
                        )
                    f.write(block)
                    print(f"\rOSV-5M  {f.tell() / SIZE:6.1%}  of 1.30 GB", end="", flush=True)
    print("\nVerifying SHA-256 ...")
    verify(part)
    part.replace(target)
    print("Model downloaded and verified.")
