"""GeoAI private runtime. This module also supplies the build-time reference probe."""

import hashlib
import io
import json
import os
from pathlib import Path
import sys


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def probe(body):
    from backend.app.studio import infer

    if body is None:
        from PIL import Image

        buf = io.BytesIO()
        Image.linear_gradient("L").convert("RGB").save(buf, "PNG")
        body = buf.getvalue()
    result = infer(body, True, False)
    if result["warnings"] or "objects" not in result:
        raise ValueError("Object detector check failed. Check Step 7 setup.")
    if "tuned" not in result:
        raise ValueError("Missing verified location layers. Run Step 11 verification first.")
    if result["epoch"] == 2 and result.get("default") != "compass":
        raise ValueError("Compass must be the default for the verified demo.")

    def pin(name):
        point = result[name]["places"][0]
        return [point["latitude"], point["longitude"]]

    return {
        "epoch": result["epoch"],
        "original": pin("original"),
        "tuned": pin("tuned"),
        "balanced": pin("balanced"),
        "combined": pin("combined"),
        **{
            k: pin(k)
            for k in ("regional", "adaptive", "refined", "ensemble", "atlas", "compass", "meridian")
            if k in result
        },
        "objects": [obj["label"] for obj in result["objects"]],
    }


def compare(actual, expected):
    from ml.inference.locations import distance
    import math

    if any(actual[k] != expected[k] for k in ("epoch", "objects")):
        raise ValueError("Demo epoch or street detections differ from the source.")
    if ("balanced" in actual) != ("balanced" in expected):
        raise ValueError("The project and demo have different prediction modes.")
    modes = ("original", "tuned", "balanced") if "balanced" in actual else ("original", "tuned")
    if ("combined" in actual) != ("combined" in expected):
        raise ValueError("The combined prediction is missing.")
    if "combined" in actual:
        modes += ("combined",)
    for key in ("regional", "adaptive", "refined", "ensemble", "atlas", "compass", "meridian"):
        if (key in actual) != (key in expected):
            raise ValueError(f"The {key} prediction is missing.")
        if key in actual:
            modes += (key,)
    for label in modes:
        coords = actual[label] + expected[label]
        if not all(map(math.isfinite, coords)):
            raise ValueError("Non-finite coordinates.")
        meters = 1000 * distance(*coords)
        if meters > 10:
            raise ValueError(f"{label} prediction changed by {meters:.2f} m.")
        print(f"  {label:9} | difference from project {meters:.2f} m")


def isolate(root):
    runtime = root / "runtime"
    if not Path(sys.executable).resolve().is_relative_to(runtime):
        raise RuntimeError("Use the launcher in the demo folder.")
    if not Path(sys.base_prefix).resolve().is_relative_to(runtime):
        raise RuntimeError("The private interpreter could not locate its Python library.")
    lib = runtime / ("Lib" if os.name == "nt" else "lib/python3.12")
    # No user site packages, project PYTHONPATH, .pth hooks or training data overrides.
    sys.path[:] = [
        str(p)
        for p in (root, runtime, runtime / "DLLs", lib, lib / "lib-dynload", lib / "site-packages")
        if p.is_dir()
    ]
    os.environ["GEOAI_DATA"] = str(root / "demo-data")
    os.chdir(root)
    return lib


def verify(root, lib):
    spec = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
    if spec.get("version") != 1 or not spec.get("files"):
        raise ValueError("Missing demo manifest.")
    print(f"Checking {len(spec['files']):,} files in {root} ...", flush=True)
    for name, expected in spec["files"].items():
        path = root / name
        if (
            not path.resolve().is_relative_to(root)
            or not path.is_file()
            or digest(path) != expected
        ):
            raise ValueError(f"Changed or missing file: {name}")
    from backend.app import explorer
    import torch, torchvision, cv2, uvicorn
    from ml.inference import engine
    from ml.training.catalog import DATA

    if DATA != root / "demo-data" or not engine.EXPORT.is_relative_to(root):
        raise ValueError("Unexpected data directory or model path.")
    modules = [torch, torchvision, cv2, uvicorn, explorer, engine]
    if spec.get("basic_language"):
        from importlib.util import find_spec

        if find_spec("lingua") is not None:
            raise ValueError("Lingua should be absent from this build.")
        from ml.signs import language

        for text, code in (
            ("No parking", "en"),
            ("ゴルフクラブ", "ja"),
            ("Central station entrance", None),
        ):
            if language([{"text": text, "score": 0.99}])["code"] != code:
                raise ValueError("Sign language clue check failed.")
        print("Language clues verified | common sign phrases and Japanese kana | no Lingua")
    else:
        import lingua

        modules.append(lingua)
    for module in modules:
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise ValueError(f"External package loaded: {module.__name__}")
    from zipfile import ZipFile

    names = explorer.examples()
    if names != spec["samples"]:
        raise ValueError("Example list has changed.")
    if names:
        with ZipFile(explorer.PHOTOS) as photos:
            if (
                sorted(photos.namelist()) != sorted(explorer.SAMPLES[n] for n in names)
                or photos.testzip() is not None
            ):
                raise ValueError("Invalid example bundle.")
    for file in (
        "PP-OCRv6_det_small.onnx",
        "PP-OCRv6_rec_small.onnx",
        "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    ):
        if not (lib / "site-packages" / "rapidocr" / "models" / file).is_file():
            raise ValueError(f"Missing local OCR file: {file}")
    if not explorer.studio.ready() or not explorer.studio.health()["export_present"]:
        raise ValueError("Both verified models are required.")
    print(f"Examples: {len(names)} | OCR files present | checking local inference ...", flush=True)
    body = explorer.example(spec["probe"]).body if spec["probe"] else None
    actual = probe(body)
    compare(actual, spec["expected"])
    print(
        f"GeoAI demo verified | epoch {actual['epoch']} | {len(actual['objects'])} objects "
        "| no training archives required.",
        flush=True,
    )


def launch():
    import webbrowser
    import uvicorn
    from backend.app.explorer import app
    from ml.inference.engine import models

    print("Loading GeoAI ...", flush=True)
    _, tuned, epoch = models()
    if tuned is None:
        raise RuntimeError("Missing verified model. Run Check GeoAI first.")

    class BrowserServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if not self.started:
                return
            url = f"http://127.0.0.1:{self.servers[0].sockets[0].getsockname()[1]}/"
            print(
                f"GeoAI | tuned epoch {epoch} | {url}\nKeep this window open. Press Ctrl+C to stop.",
                flush=True,
            )
            if "--no-browser" not in sys.argv:
                try:
                    webbrowser.open(url)
                except (OSError, webbrowser.Error):
                    print("Open the address above in your browser.")

    # Let the OS reserve a free loopback port. Open the browser only after binding.
    BrowserServer(uvicorn.Config(app, host="127.0.0.1", port=0, access_log=False)).run()


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    library = isolate(here)
    if "--check" in sys.argv:
        verify(here, library)
    else:
        launch()
