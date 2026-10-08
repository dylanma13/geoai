"""Offline sign review. The HTML contains only re-encoded thumbnails and escaped text."""

from base64 import b64encode
from html import escape
from io import BytesIO

from PIL import Image


def card(im, label, lines, clue, notes):
    preview = im.convert("RGB")
    preview.thumbnail((1050, 710), Image.Resampling.LANCZOS)
    data = BytesIO()
    preview.save(data, "JPEG", quality=89, exif=b"")
    src = b64encode(data.getvalue()).decode("ascii")
    shapes, words = [], []
    for item in lines:
        points = " ".join(f"{x * 1000:.2f},{y * 1000:.2f}" for x, y in item["box"])
        style = "clear" if item["score"] >= 0.85 else "weak"
        shapes.append(f'<polygon class="{style}" points="{points}"/>')
        words.append(
            f'<li><b dir="auto">{escape(item["text"])}</b>'
            f'<span class="{style}">{item["score"]:.0%}</span></li>'
        )
    hint = escape(clue["name"])
    reason = escape(clue["reason"])
    return f"""<article><div class="frame"><img alt="Street photograph or sign" src="data:image/jpeg;base64,{src}">
    <svg aria-hidden="true" viewBox="0 0 1000 1000" preserveAspectRatio="none">{"".join(shapes)}</svg></div>
    <div class="info"><small>{escape(label)}</small><h2>{hint}</h2><p>{reason}</p>
    <ul>{"".join(words) or "<li>No text retained</li>"}</ul>
    {"".join('<p class="note">' + escape(note) + "</p>" for note in notes)}</div></article>"""


def gallery(path, title, subtitle, cards):
    template = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GeoAI · Sign reader</title>
<style>
*{box-sizing:border-box}body{background:#09151b;color:#edf7fa;font:16px/1.5 system-ui;margin:0 auto;
padding:26px 5vw 50px;max-width:1240px}header,footer{color:#a2b7bf}header{border-bottom:1px solid #28424c;
display:flex;justify-content:space-between;padding-bottom:16px}header b,.clear,h2{color:#69e5bd}
h1{letter-spacing:-.04em;font-size:clamp(28px,4vw,44px);margin:28px 0 4px;line-height:1.15}
p,small{color:#adc4cb;margin:3px 0 12px}small{font-size:12px;letter-spacing:.07em;text-transform:uppercase}
article{display:grid;grid-template-columns:1.65fr 1fr;gap:22px;align-items:center;padding:18px;
background:#0e232d;border-radius:16px;border:1px solid #27404b;margin:20px 0}
.frame{position:relative;overflow:hidden;border-radius:9px}img,svg{display:block;width:100%}
svg{position:absolute;inset:0;height:100%}polygon{fill:currentColor;fill-opacity:.05;stroke:currentColor;
stroke-width:2;vector-effect:non-scaling-stroke}.weak{color:#ffc77d}h2{font-size:25px;margin:3px 0 0}
ul{padding:0;max-height:280px;overflow:auto}li{display:flex;justify-content:space-between;gap:12px;
font-size:14px;padding:8px 0;border-top:1px solid #314955}li b{overflow-wrap:anywhere}
.note{color:#e2edf1;font-size:14px;margin:4px 0}.info{min-width:0}footer{font-size:13px;margin-top:26px}
@media(max-width:740px){article{grid-template-columns:1fr;gap:12px;padding:13px}}
</style><header><b>GeoAI</b><span>LOCAL &nbsp; / &nbsp; SIGN READER</span></header>"""
    ending = """<footer>Percentages are OCR recognition scores. Green boxes mark text eligible for language
analysis. Amber marks lower scores. Photos may contain other text that was filtered out.
OSV-5M examples, when shown, are resized thumbnails by Astruc et al. (CC BY-SA 4.0).
Keep personal previews private.</footer></html>"""
    page = template + f"<h1>{escape(title)}</h1><p>{escape(subtitle)}</p>" + "".join(cards) + ending
    path.write_text(page, encoding="utf-8")
