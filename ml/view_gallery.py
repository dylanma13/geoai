"""A local results explorer with embedded photos, comparisons and an offline world map."""

from base64 import b64encode
from html import escape
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from ml.training.catalog import ROOT
from ml.views import METHODS, boxes

DESCRIPTIONS = {
    "baseline": "The original model's highest-scoring guess.",
    "consensus": "Chooses a guess supported by nearby predictions among the original top 32.",
    "center_zoom": "Gives a tighter center crop 20% of the vote on the original locations.",
    "edges": "Gives each of the two edge crops 10% of the vote on the original locations.",
    "all_votes": "Shares 20% of the vote equally across the three extra crops.",
    "fusion": "Blends the original image features equally with the mean of three crops, then predicts a fresh set of locations.",
}


def example(image, record):
    w, h = image.size
    regions = [[x / w, y / h, (r - x) / w, (b - y) / h] for x, y, r, b in boxes(image.size)]
    im = image.convert("RGB")
    im.thumbnail((1000, 800), Image.Resampling.LANCZOS)
    data = BytesIO()
    im.save(data, "JPEG", quality=88, exif=b"")
    return dict(
        **record,
        src="data:image/jpeg;base64," + b64encode(data.getvalue()).decode("ascii"),
        regions=regions,
        landscape=w >= h,
    )


def gallery(path, examples, label, report=None):
    page = Path(__file__).with_name("view_gallery.html").read_text(encoding="utf-8")
    earth = (ROOT / "frontend" / "public" / "earth.svg").read_text(encoding="utf-8")
    earth = earth.replace("#425476", "#365959").replace("#192b46", "#152f36")
    world = b64encode(earth.encode()).decode("ascii")
    compared = None
    if report:
        compared = {k: report[k] for k in ("metrics", "paired")}
        heading = f"Test 04 &nbsp; / &nbsp; {len(report['records']):,} photos"
        if report.get("remainder"):
            heading += " &nbsp; / &nbsp; Pilot sequences excluded"
    else:
        heading = "Single photo &nbsp; / &nbsp; Local preview"
    payload = json.dumps(
        dict(items=examples, labels=METHODS, descriptions=DESCRIPTIONS, report=compared),
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    path.write_text(
        page.replace("@@WORLD@@", world)
        .replace("@@HEADING@@", heading)
        .replace("@@DEVICE@@", escape(label))
        .replace("@@DATA@@", payload),
        encoding="utf-8",
    )
