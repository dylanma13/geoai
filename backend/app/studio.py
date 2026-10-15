"""Local GeoAI comparison page. No persistence of image uploads."""

from functools import lru_cache
import logging
from pathlib import Path
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.app.main import decode, limit, ready
from ml.inference import engine

app = FastAPI(title="GeoAI Studio", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
gate = Lock()
log = logging.getLogger("uvicorn.error")


@app.get("/")
def studio():
    return FileResponse(
        Path(__file__).with_name("studio.html"),
        headers={
            "Content-Security-Policy": "default-src 'self'; img-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'",
            "Cache-Control": "no-store",
        },
    )


@app.get("/earth.svg")
def atlas():
    return FileResponse(
        Path(__file__).resolve().parents[2] / "frontend/public/earth.svg",
        media_type="image/svg+xml",
    )


@app.get("/health")
def health():
    return {
        "weights_present": ready(),
        "export_present": engine.EXPORT.is_file(),
        "references_present": engine.has_reference_models(),
    }


@lru_cache(maxsize=1)
def detector():
    from ml.objects import Detector

    return Detector()


def inspect_signs(image):
    from ml.signs import language, read

    lines = read(image)
    return {"language": language(lines), "lines": lines[:12]}


def infer(body, objects, text, high_resolution=False):
    start = perf_counter()
    with decode(body) as image:
        if min(image.size) < 32:
            raise HTTPException(422, "Use a photo at least 32 pixels on each side.")
        if not ready():
            raise HTTPException(503, "Complete the GeoAI model setup first.")
        try:
            result = engine.locate(image, True) if high_resolution else engine.locate(image)
        except Exception as exc:
            log.exception("GeoAI inference failed")
            raise HTTPException(
                500, "Check the server log and verify the installed model files."
            ) from exc
        result["warnings"] = []
        if objects:
            try:
                result["objects"] = detector().detect(image)
            except Exception:
                result["warnings"].append(
                    "Object detection unavailable. Run python -m scripts.objects setup."
                )
        if text:
            try:
                result["signs"] = inspect_signs(image)
            except Exception:
                result["warnings"].append(
                    "Text analysis unavailable. Check the optional OCR dependencies."
                )
    result["elapsed_ms"] = round((perf_counter() - start) * 1000)
    return result


@app.post("/predict")
async def predict(
    request: Request, objects: bool = False, text: bool = False, high_resolution: bool = False
):
    origin = request.headers.get("origin")
    if request.headers.get("sec-fetch-site") == "cross-site" or (
        origin and origin != str(request.base_url).rstrip("/")
    ):
        raise HTTPException(403, "Open GeoAI Studio directly in this browser.")
    if request.headers.get("content-type", "").split(";")[0].lower() not in (
        "image/jpeg",
        "image/png",
        "image/webp",
    ):
        raise HTTPException(415, "Choose a JPEG, PNG or WebP.")
    if not gate.acquire(blocking=False):
        raise HTTPException(429, "Another photo is being processed. Retry in a moment.")
    try:
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > limit:
                raise HTTPException(413, "Use a photo up to 15 MB.")
            body.extend(chunk)
        if not body:
            raise HTTPException(400, "Choose a non-empty image.")
        if high_resolution:
            return await run_in_threadpool(infer, body, objects, text, True)
        return await run_in_threadpool(infer, body, objects, text)
    finally:
        gate.release()


@app.get("/globe.js")
def globe_script():
    return FileResponse(Path(__file__).with_name("globe.js"), media_type="text/javascript")
