"""Self-contained object inspection gallery. No scripts or external resources."""

from base64 import b64encode
from html import escape
from io import BytesIO

from PIL import Image


def preview(im, bound, alt):
    thumb = im.convert("RGB")
    thumb.thumbnail((bound, bound), Image.Resampling.LANCZOS)
    stream = BytesIO()
    thumb.save(stream, "JPEG", quality=90, exif=b"")
    data = b64encode(stream.getvalue()).decode("ascii")
    return f'<img src="data:image/jpeg;base64,{data}" alt="{escape(alt)}">'


def card(im, label, record, notes):
    shapes, rows = [], []
    target = record["target"]
    title = "No eligible target"
    for i, obj in enumerate(record["objects"]):
        x, y, right, bottom = obj["box"]
        name = escape(obj["label"].title())
        style = "selected" if i == target else "other"
        if i == target:
            title = name
        shapes.append(
            f'<rect x="{1000 * x:.2f}" y="{1000 * y:.2f}" width="{1000 * (right - x):.2f}" '
            f'height="{1000 * (bottom - y):.2f}" class="{style}"><title>{name}</title></rect>'
        )
        rows.append(f'<li class="{style}"><span>{name}</span><b>{obj["score"]:.0%}</b></li>')
    samples = ""
    if record["crops"]:
        for box, caption in zip(record["crops"], ("Center zoom", "Object zoom"), strict=True):
            samples += f"<figure>{preview(im.crop(box), 380, caption)}<figcaption>{caption}</figcaption></figure>"
    else:
        samples = "<p>Both zoom methods use consensus for this photo.</p>"
    stats = "".join(f"<p>{escape(note)}</p>" for note in notes)
    if "error_km" in record:
        err = record["error_km"]
        delta = err["center_zoom"] - err["object_zoom"]
        if abs(delta) < 0.05:
            badge = "Same error as center zoom to within 0.05 km"
        else:
            badge = (
                f"{abs(delta):,.1f} km "
                + ("closer than" if delta > 0 else "farther than")
                + " center zoom"
            )
        stats += f'<p class="outcome">{badge}</p>'
    return f"""<article><div class="frame">{preview(im, 1000, "Input street scene")}
    <svg aria-hidden="true" viewBox="0 0 1000 1000" preserveAspectRatio="none">{"".join(shapes)}</svg></div>
    <section><small>{escape(label)}</small><h2>{title}</h2><div class="pair">{samples}</div>
    <ul>{"".join(rows) or "<li>No street objects retained</li>"}</ul>{stats}</section></article>"""


def panel(metrics, comparisons, device):
    body = []
    for key, row in metrics.items():
        label = key.replace("_", " ").title()
        body.append(
            f'<tr><th scope="row">{escape(label)}</th><td>{row["geoscore"]:,.2f}</td>'
            f"<td>{row['median_km']:,.2f} km</td><td>{row['within_25km_pct']:.2f}%</td>"
            f"<td>{row['within_200km_pct']:.2f}%</td></tr>"
        )
    cards = []
    for k, title in (
        ("consensus", "Object zoom vs consensus"),
        ("center_zoom", "Object zoom vs center zoom"),
    ):
        diff = comparisons["object_zoom_vs_" + k]
        lo, hi = diff["bootstrap_95_pct"]
        change = diff["geoscore_delta"]
        if not diff["moved"]:
            verdict = "No predictions changed."
        elif lo <= 0 <= hi:
            verdict = "The interval includes zero. The direction of the effect is uncertain."
        elif lo > 0:
            verdict = "The interval favors object zoom on this sample."
        else:
            verdict = "The interval favors the comparison method on this sample."
        cards.append(f"""<div class="compare"><b>{title}</b>
            <div class="score">{change:+.2f} <span>GeoScore</span></div>
            <p>Paired 95% interval [{lo:+.2f}, {hi:+.2f}]</p>
            <p>{diff["moved"]:,} changed · {diff["gained_25km"]} gained and {diff["lost_25km"]} lost within 25 km</p>
            <p class="intro">{verdict}</p></div>""")
    return f"""<div class="results"><div class="scroll" tabindex="0"><table>
    <thead><tr><th scope="col">Method</th><th scope="col">GeoScore ↑</th><th scope="col">Median error ↓</th>
    <th scope="col">Within 25 km</th><th scope="col">Within 200 km</th></tr></thead>
    <tbody>{"".join(body)}</tbody></table></div>
    <div class="cards">{"".join(cards)}</div>
    <details><summary>How to read these results</summary>
    <p>Baseline picks the highest-scoring location. Consensus also considers how close the top 32 guesses
    are to one another. Each zoom method combines 80% of the original geographic score for each candidate
    with 20% from one additional view. The two views use the same crop size.</p>
    <p>Every photo counts. Both zoom methods keep consensus when no object qualifies. A gain within
    25 km means the new guess crossed that threshold in the right direction. A loss means the reverse.
    Intervals use 2,000 paired resamples of camera sequences. Small numbers of changed guesses make these
    estimates especially uncertain. This is an exploratory comparison on a previously inspected test set.</p>
    <p>Detector · YOLOX-S on OpenCV CPU &nbsp; / &nbsp; Crop encoder · {escape(device)}</p></details></div>
    <h2>Inspect the crops</h2>"""


def gallery(path, title, subtitle, cards, summary=""):
    start = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>GeoAI · Object review</title>
<style>
*{box-sizing:border-box}body{background:#09151b;color:#edf7fa;font:16px/1.5 system-ui;margin:auto;
padding:28px 5vw 50px;max-width:1320px}header,footer,small,figcaption,.intro{color:#adc4cb}
header{display:flex;justify-content:space-between;border-bottom:1px solid #28424c;padding-bottom:16px}
header b,.selected,h2{color:#69e5bd}.other{color:#ffc77d}
h1{font-size:clamp(28px,4vw,44px);letter-spacing:-.04em;line-height:1.15;margin:28px 0 6px}
h2{font-size:24px;margin:3px 0 12px}small{letter-spacing:.08em;text-transform:uppercase}
p{margin:3px 0}article{display:grid;grid-template-columns:minmax(0,1.8fr) minmax(265px,1fr);gap:24px;
align-items:center;background:#0e232d;border-radius:16px;border:1px solid #27404b;margin:22px 0;padding:18px}
.frame{position:relative}img{display:block;width:100%;border-radius:8px}svg{position:absolute;inset:0;width:100%;height:100%}
rect{stroke:currentColor;fill:currentColor;fill-opacity:.08;stroke-width:2;vector-effect:non-scaling-stroke}
rect.selected{stroke-width:3}section{font:14px/1.55 system-ui;font-variant-numeric:tabular-nums;min-width:0}
.pair{display:flex;gap:10px}figure{margin:0;flex:1;min-width:0}figcaption{margin-top:4px}
ul{padding:0;max-height:114px;overflow:auto}li{border-top:1px solid #314955;display:flex;justify-content:space-between;padding:5px 0}
footer{font-size:13px}a{color:#a9d9f3}
.results{font-size:15px;font-variant-numeric:tabular-nums;margin:22px 0 28px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;white-space:nowrap}
th,td{text-align:right;border-bottom:1px solid #304652;padding:11px 14px 11px 0}
th:first-child{text-align:left}thead{font-size:13px;color:#adc4cb}tbody tr:last-child{color:#69e5bd}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:22px 0 12px}
.compare{padding:18px 22px;border:1px solid #27404b;border-radius:14px;background:#0e232d}
.score{font-size:30px;letter-spacing:-.04em;margin:5px 0}.score span{color:#adc4cb;font-size:16px;letter-spacing:0}
.compare .intro{margin-top:12px}details{color:#adc4cb}summary{cursor:pointer;color:#b5dbfa}
details p{margin:10px 0;max-width:88ch}.outcome{color:#b5dbfa;margin-top:10px}
@media(max-width:760px){.cards{grid-template-columns:1fr}.results{font-size:14px}.compare{padding:16px}}
@media(max-width:760px){article{grid-template-columns:100%;padding:12px;gap:12px}}
</style><header><b>GeoAI</b><span>07 &nbsp; / &nbsp; OBJECT REVIEW</span></header>"""
    key = """<p class="intro"><b class="selected">Green</b> marks the selected object.
    <b class="other">Amber</b> marks other detections. Percentages are detector scores.</p>"""
    end = """<footer>Location estimates are experimental. Object scores do not measure location accuracy.
    Test 04 images, when shown, are resized, cropped and annotated from
    <a href="https://huggingface.co/datasets/osv5m/osv5m">OpenStreetView-5M</a> by Astruc et al.
    These image adaptations share the <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a> license.
    Keep personal previews private.</footer></html>"""
    path.write_text(
        start
        + f'<h1>{escape(title)}</h1><p class="intro">{escape(subtitle)}</p>'
        + summary
        + key
        + "".join(cards)
        + end,
        encoding="utf-8",
    )
