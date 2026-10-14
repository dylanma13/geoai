"""Local-only image geolocation. No remote inference or storage."""

import logging
import platform
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from PIL import Image, ImageOps

from ml.inference.weights import WEIGHTS, SIZE, ModelError

app = FastAPI(title="GeoAI", version="0.2.0")
limit = 15 * 1024 * 1024
inference_lock = Lock()
log = logging.getLogger("uvicorn.error")


def installed(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def ready():
    return WEIGHTS.is_file() and WEIGHTS.stat().st_size == SIZE


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "GeoAI",
        "python": platform.python_version(),
        "packages": {name: installed(name) for name in ("fastapi", "pillow", "torch", "openvino")},
        "weights_present": ready(),
    }


def decode(body):
    try:
        with Image.open(BytesIO(body), formats=("JPEG", "PNG", "WEBP")) as photo:
            w, h = photo.size
            if w * h > 40_000_000 or max(w, h) > 20 * min(w, h):
                raise HTTPException(
                    413, "Use a photo under 40 megapixels with a standard aspect ratio."
                )
            if getattr(photo, "is_animated", False):
                raise HTTPException(415, "Choose a still photo.")
            # Correct phone orientation. The model receives only RGB pixels.
            return ImageOps.exif_transpose(photo).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Cannot read that photo. Try another JPEG, PNG or WebP.") from exc


def infer(body):
    started = perf_counter()
    with decode(body) as image:
        if not ready():
            raise HTTPException(503, "Run the GeoAI model setup command first.")
        try:
            from ml.inference import engine

            result = engine.locate(image)
            guesses = result[result["default"]]["places"]
        except ModelError as exc:
            raise HTTPException(503, str(exc)) from exc
        except ImportError as exc:
            raise HTTPException(
                503, "Check your installation with uv sync --locked --extra ml."
            ) from exc
        except Exception as exc:
            log.exception("Local prediction failed")
            raise HTTPException(
                500, "Prediction failed. Check the FastAPI terminal for details."
            ) from exc
    return {
        "model": result["default"],
        "candidates": guesses,
        "elapsed_ms": round((perf_counter() - started) * 1000),
    }


@app.post(
    "/predict",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                mime: {"schema": {"type": "string", "format": "binary"}}
                for mime in ("image/jpeg", "image/png", "image/webp")
            },
        }
    },
)
async def predict(request: Request):
    """Send raw JPEG, PNG or WebP bytes. Returns up to three ranked estimates in degrees."""
    mime = request.headers.get("content-type", "").split(";")[0].lower()
    if mime not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(415, "Choose a JPEG, PNG or WebP photo.")
    if not inference_lock.acquire(blocking=False):
        raise HTTPException(429, "A photo is already being processed. Retry in a moment.")
    try:
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > limit:
                raise HTTPException(413, "Choose a photo up to 15 MB.")
            body.extend(chunk)
        if not body:
            raise HTTPException(400, "The image file is empty.")
        return await run_in_threadpool(infer, body)
    finally:
        inference_lock.release()
