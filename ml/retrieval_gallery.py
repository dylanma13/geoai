"""Local visual comparison. Thumbnails are embedded without EXIF metadata."""

import base64
from html import escape
from io import BytesIO
import zipfile
from PIL import Image, ImageOps

from ml.training.dataset import read_image
from ml.training.features import ARCHIVE


def thumbnail(image):
    im = ImageOps.fit(image, (480, 300), method=Image.Resampling.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=85, exif=b"")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def point(pair):
    return f"{pair[0]:.3f}°, {pair[1]:.3f}°"


def render(path, title, training, examples, summary=None):
    header = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GeoAI · Visual matches</title>
<style>
*{box-sizing:border-box}body{background:#09151b;color:#f1f6f7;font:16px/1.5 system-ui;margin:0 auto;
padding:30px 4vw 50px;max-width:1440px}header,footer{color:#a2b7bf}header{border-bottom:1px solid #28424c;
display:flex;justify-content:space-between;padding-bottom:14px}header b,em{color:#69e5bd;font-style:normal}
h1{letter-spacing:-.04em;font-size:clamp(28px,4vw,48px);margin:25px 0 4px}
p{margin:0 0 18px;color:#acc2cb}section{margin:18px 0 28px}h2{font-size:17px;margin:0 0 8px}
.grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px}figure{margin:0;background:#112730;
border:1px solid #28464e;border-radius:12px;overflow:hidden}figure:first-child{border-color:#69e5bd}
img{width:100%;display:block;aspect-ratio:8/5;object-fit:cover}figcaption{padding:10px;font-size:13px}
small{color:#adc5ce;display:block;margin:2px 0;font-size:12px}aside{margin:10px 0;color:#bfd2d9;
display:flex;gap:10px 24px;flex-wrap:wrap;font-variant-numeric:tabular-nums;font-size:14px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:9px;text-align:right;border-bottom:1px solid #28444f}td:first-child,th:first-child{text-align:left}
th{color:#a8c5ce;font-size:13px;font-weight:500}footer{border-top:1px solid #28424c;padding-top:20px;font-size:13px}
@media(max-width:900px){.grid{grid-template-columns:1fr 1fr}figure:first-child{grid-column:1/-1}table{font-size:13px}td,th{padding:5px}}
</style><header><b>GeoAI</b><span>LOCAL &nbsp; / &nbsp; IMAGE RETRIEVAL</span></header>"""
    out = [
        header,
        f"<h1>{escape(title)}</h1>",
        f"<p>{len(training):,} training references · Matches are ranked by visual similarity. Cosine scores are not probabilities.</p>",
    ]
    if summary:
        out.append(
            '<div style="overflow:auto"><table><tr><th>Method</th><th>GeoScore</th><th>Median error</th>'
            "<th>Within 25 km</th><th>Within 200 km</th></tr>"
        )
        for name, row in summary.items():
            out.append(
                f"<tr><td>{name.title()}</td><td>{row['geoscore']:.2f}</td><td>{row['median_km']:.1f} km</td>"
                f"<td>{row['within_25km_pct']:.2f}%</td><td>{row['within_200km_pct']:.2f}%</td></tr>"
            )
        out.append(
            "</table></div><p>Examples follow archive order. Distances below the photos are GPS errors.</p>"
        )
    with zipfile.ZipFile(ARCHIVE) as z:
        for n, (src, caption, matches, annotations) in enumerate(examples, 1):
            out.append(
                f'<section><h2>{n:02} &nbsp; {escape(caption)}</h2><div class="grid">'
                f'<figure><img src="{src}" alt="Input photo"><figcaption><em>Input photo</em>'
                "<small>Query image</small></figcaption></figure>"
            )
            for rank, (i, value) in enumerate(matches, 1):
                ident, member, lat, lon, _, country = training[i][:6]
                with read_image(z, member) as im:
                    photo = thumbnail(im)
                out.append(
                    f'<figure><img src="{photo}" alt="Visual match {rank}"><figcaption>'
                    f"<b>{rank} &nbsp; {escape(country or '—')}</b> · cosine {value:.3f}"
                    f"<small>{point((lat, lon))}</small><small>ID {ident}</small></figcaption></figure>"
                )
            out.append(
                "</div><aside>"
                + "".join(f"<span>{escape(s)}</span>" for s in annotations)
                + "</aside></section>"
            )
    out.append(
        "<footer>OSV-5M · Astruc et al. · CC BY-SA 4.0 · Cropped thumbnails for local review. "
        "Photo IDs refer to the source archive. Keep personal photo previews private.</footer></html>"
    )
    path.write_text("".join(out), encoding="utf-8")
