"""Local, self-contained comparison of the original and tuned four-view predictions."""

from base64 import b64encode
from html import escape
import zipfile

from ml.view_gallery import example
from ml.training.catalog import ROOT
from ml.training.dataset import read_image


def start(title, subtitle):
    land = (ROOT / "frontend" / "public" / "earth.svg").read_bytes().replace(b"#425476", b"#355457")
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GeoAI · Fine-tuning</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;background:#091719;color:#effafb;max-width:1210px;
padding:26px 4vw 60px;font:15px/1.55 system-ui;font-variant-numeric:tabular-nums}
header,.flex{display:flex;justify-content:space-between;gap:15px;align-items:center;flex-wrap:wrap}
header{border-bottom:1px solid #2a4245;padding-bottom:15px;letter-spacing:.07em;font-size:12px}
header b{font-size:21px;letter-spacing:-.035em}b,.good,a{color:#72edc5}.old,.bad{color:#ffd090}
p,small,header,footer,th{color:#adc5ca}h1,h2,p{margin:0}
h1{margin-top:23px;font-size:clamp(30px,4vw,46px);letter-spacing:-.045em}h2{margin-top:22px;font-size:22px}
article,section{border:1px solid #284448;border-radius:15px;padding:17px;background:#0e2226;margin:18px 0}
section{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;margin-bottom:12px}
td,th{text-align:right;padding:9px;border-bottom:1px solid #29464b}th:first-child,td:first-child{text-align:left}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:center;margin:12px 0}
img,svg{display:block;width:100%;border-radius:9px}img{max-height:360px;object-fit:contain;background:#061315}
svg{background:#0a1a25}.points{display:flex;gap:8px 25px;flex-wrap:wrap}
details{margin:15px 0}summary{cursor:pointer;color:#bbd8f6}footer{font-size:13px;margin-top:23px}
@media(max-width:750px){.grid{grid-template-columns:1fr}section,article{padding:12px}.flex{gap:4px}body{font-size:14px}}
</style><header><b>GeoAI</b><span>10 &nbsp; / &nbsp; FINE-TUNING</span></header>
<svg width="0" height="0" aria-hidden="true"><defs><image id="world" width="1440" height="720"
href="data:image/svg+xml;base64,"""
        + b64encode(land).decode("ascii")
        + f'"/></defs></svg><h1>{escape(title)}</h1><p>{escape(subtitle)}</p>'
    )


def scene(image, r):
    src = example(image, {})["src"]
    title = "Personal photo"
    keys = [("original", "Original", "#ffd090", 21), ("tuned", "Tuned", "#72edc5", 14)]
    status = ""
    if "truth" in r:
        title = f"Test 04 · {int(r['id'])}"
        keys.insert(0, ("truth", "Actual", "#effafb", 28))
        d = r["original_km"] - r["tuned_km"]
        word = "closer" if d > 0 else "farther away"
        color = "good" if d > 0 else "bad"
        status = (
            f'<span class="{color}">Tuned guess is {abs(d):,.1f} km {word}</span>'
            if abs(d) >= 0.05
            else "<small>Similar error within 0.05 km</small>"
        )
    labels, pins = [], []
    for key, label, color, radius in keys:
        lat, lon = r[key]
        x, y = 4 * (lon + 180), 4 * (90 - lat)
        pins.append(
            f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{radius}" fill="{color}" stroke="#091719" stroke-width="3"/>'
        )
        coords = f"{lat:.4f}°, {lon:.4f}°"
        value = f"{r[key + '_km']:,.1f} km error" if key + "_km" in r else coords
        labels.append(
            f'<span style="color:{color}" title="{coords}">● {label} &nbsp; {value}</span>'
        )
    return f"""<article><div class="flex"><strong>{title}</strong>{status}</div>
    <div class="grid"><img alt="Input photo" src="{src}"><svg role="img" aria-label="Geographic predictions"
    viewBox="0 0 1440 720"><use href="#world"/>{"".join(pins)}</svg></div>
    <div class="points">{"".join(labels)}</div></article>"""


def finish(path, parts):
    parts.append(
        "<footer>Map outline from Natural Earth. Nearby markers may overlap.</footer></html>"
    )
    tmp = path.with_suffix(".html.tmp")
    tmp.write_text("".join(parts), encoding="utf-8")
    tmp.replace(path)


def preview(path, image, points):
    parts = [
        start(
            "Two estimates, one photo",
            "The candidate is experimental. Both estimates use four image views. Keep this preview private.",
        ),
        scene(image, points),
    ]
    finish(path, parts)


def gallery(path, report, rows, archive):
    config, dev, d = report["config"], report["validation"], report["paired"]
    parts = [
        start(
            f"{config['training']:,} training photos",
            f"Epoch {dev['chosen']} selected on {config['validation']:,} validation images · {len(rows):,} Test 04 comparisons",
        )
    ]
    parts.append(
        "<section><table><tr><th>Method</th><th>GeoScore ↑</th><th>Median error ↓</th>"
        "<th>Within 25 km</th><th>Within 200 km</th></tr>"
    )
    for k, m in report["metrics"].items():
        name = "Original fusion" if k == "fusion" else "Tuned fusion"
        parts.append(
            f"<tr><td>{name}</td><td>{m['geoscore']:,.2f}</td><td>{m['median_km']:,.2f} km</td>"
            f"<td>{m['within_25km_pct']:.2f}%</td><td>{m['within_200km_pct']:.2f}%</td></tr>"
        )
    lo, hi = d["bootstrap_95_pct"]
    text = (
        "The interval includes zero. The direction of change is uncertain."
        if lo <= 0 <= hi
        else (
            "The interval favors the tuned model on this sample."
            if lo > 0
            else "The interval favors the original model on this sample."
        )
    )
    parts.append(
        f"</table><strong>{d['geoscore_delta']:+.2f} GeoScore</strong> · Paired 95% interval [{lo:+.2f}, {hi:+.2f}]"
        f" · {d['gained_25km']} gained and {d['lost_25km']} lost within 25 km<p>{text}</p></section>"
    )
    parts.append(
        "<details><summary>Validation and interpretation</summary>"
        f"<p>Original single-view validation GeoScore {dev['original']['geoscore']:,.2f}</p>"
    )
    for entry in dev["epochs"]:
        parts.append(
            f"<p>Epoch {entry['epoch']} · validation GeoScore {entry['metrics']['geoscore']:,.2f}</p>"
        )
    parts.append(
        "<p>Only the prediction layers were fine-tuned. Both test methods use the same four-view features. "
        "The interval uses 2,000 paired resamples of camera sequences. This sample has been reviewed before. "
        "Use a separate test archive for final performance claims.</p></details>"
    )
    parts.append(
        "<h2>Largest changes</h2><p>Examples alternate improvements and setbacks by distance, then follow sample order. "
        "The table above uses all queries.</p>"
    )
    records = report["records"]

    def delta(i):
        return records[i]["original_km"] - records[i]["tuned_km"]

    ranked = sorted(range(len(rows)), key=delta)
    wins = [i for i in reversed(ranked) if delta(i) > 0][:7]
    losses = [i for i in ranked if delta(i) < 0][:7]
    order = [i for j in range(7) for group in (wins, losses) for i in group[j : j + 1]]
    chosen = list(dict.fromkeys(order + list(range(len(rows)))))[:16]
    with zipfile.ZipFile(archive) as z:
        for i in chosen:
            with read_image(z, rows[i][1]) as im:
                parts.append(scene(im, records[i]))
    parts.append(
        '<footer>Test photos resized from <a href="https://huggingface.co/datasets/osv5m/osv5m">OpenStreetView-5M</a> '
        'by Astruc et al. Image adaptations use <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.</footer>'
    )
    finish(path, parts)
