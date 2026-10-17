"""Serve the globe, local photo examples and the shared prediction API."""

from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile, BadZipFile

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.app import studio
from ml.training.catalog import RAW
from ml.training.holdout import ARCHIVE

app = FastAPI(title="GeoAI Explorer", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
app.post("/predict")(studio.predict)
app.get("/earth.svg")(studio.atlas)
app.get("/health")(studio.health)
UI = Path(__file__).with_name("explorer_ui")
PHOTOS = RAW / ARCHIVE
SAMPLES = {
    "desert": "04/4105150892883516.jpg",
    "tropics": "04/721245032236530.jpg",
    "street": "04/432511514521949.jpg",
    "forest": "04/830130287589651.jpg",
}
ASSETS = {"app.js": "text/javascript", "world.js": "text/javascript", "style.css": "text/css"}


@app.get("/")
def index():
    return FileResponse(
        UI / "index.html",
        headers={
            "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; "
            "style-src 'self' 'unsafe-inline'; script-src 'self'; "
            "object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
            "Cache-Control": "no-store",
        },
    )


@app.get("/ui/{name}")
def asset(name: str):
    if name not in ASSETS:
        raise HTTPException(404)
    return FileResponse(UI / name, media_type=ASSETS[name], headers={"Cache-Control": "no-store"})


@lru_cache(maxsize=1)
def available(size, modified):
    with ZipFile(PHOTOS) as archive:
        return [
            key
            for key, member in SAMPLES.items()
            if member in archive.NameToInfo
            and 0 < archive.getinfo(member).file_size <= studio.limit
        ]


@app.get("/examples")
def examples():
    try:
        stamp = PHOTOS.stat()
        return available(stamp.st_size, stamp.st_mtime_ns)
    except (OSError, BadZipFile):
        return []


@app.get("/examples/{name}")
def example(name: str):
    if name not in SAMPLES:
        raise HTTPException(404)
    try:
        with ZipFile(PHOTOS) as archive:
            info = archive.getinfo(SAMPLES[name])
            if info.file_size > studio.limit:
                raise HTTPException(413)
            return Response(
                archive.read(info),
                media_type="image/jpeg",
                headers={"Cache-Control": "private, max-age=120"},
            )
    except (OSError, KeyError, BadZipFile) as exc:
        raise HTTPException(404, "Example unavailable. Choose a photo instead.") from exc
