"""Offline comparison of predictions and visual matches from different gallery sizes."""

from html import escape
import zipfile

from ml.training.catalog import RAW, relative
from ml.training.dataset import read_image
from ml.training.holdout import ARCHIVE
from ml.retrieval_gallery import thumbnail

LABELS = {
    "fusion": "Feature fusion",
    "fusion_00": "Fusion + Archive 00",
    "fusion_expanded": "Fusion + expanded",
}


def choose(records, method):
    def gain(i):
        err = records[i]["error_km"]
        return err["fusion"] - err[method]

    order = sorted(range(len(records)), key=gain)
    a, b = [i for i in reversed(order) if gain(i) > 0][:6], [i for i in order if gain(i) < 0][:6]
    return list(
        dict.fromkeys(
            [i for j in range(6) for group in (a, b) for i in group[j : j + 1]]
            + list(range(len(records)))
        )
    )[:14]


def picture(src, caption, detail):
    return (
        f'<figure><img src="{src}" loading="lazy" alt="{escape(caption)}">'
        f"<figcaption><b>{escape(caption)}</b><small>{escape(detail)}</small></figcaption></figure>"
    )


def write(path, report, rows, catalog):
    metrics = report["metrics"]
    records = report["records"]
    last = list(metrics)[-1]
    selected = choose(records, last)
    by_shard, thumbs = {}, {}
    for i in selected:
        for item in records[i]["matches"]:
            ident = int(item["id"])
            entry = catalog.execute(
                "SELECT s.shard,s.member,l.country FROM samples s JOIN labels l USING(id) "
                "WHERE s.id=? AND s.val=0",
                (ident,),
            ).fetchone()
            if not entry:
                raise ValueError("Reference missing from the training split.")
            shard, member, country = entry
            by_shard.setdefault(shard, {})[ident] = (member, country)
    for shard, refs in by_shard.items():
        with zipfile.ZipFile(RAW / relative(shard)) as z:
            for ident, (name, country) in refs.items():
                with read_image(z, name) as im:
                    thumbs[ident] = thumbnail(im), shard, country
    archives = report["bank"]["archives"]
    n = sum(r["references"] for r in archives)
    html = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GeoAI · Reference search</title>
<style>
*{box-sizing:border-box}body{background:#091719;color:#eefafb;font:15px/1.5 system-ui;
font-variant-numeric:tabular-nums;max-width:1290px;margin:auto;padding:25px 4vw 42px}
header,aside{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{border-bottom:1px solid #345455;padding-bottom:17px}header b{font-size:21px}
header b,a,em,.up{color:#72edc5;font-style:normal}.down{color:#ffca80}
h1{font-size:clamp(28px,4vw,44px);letter-spacing:-.04em;margin:22px 0 0}
small,header,p,footer,summary{color:#adc6cb}p{margin:4px 0 14px}
section,article{background:#0e2226;margin:16px 0;border:1px solid #284448;border-radius:15px;padding:17px}
section{overflow:auto}table{width:100%;white-space:nowrap;border-collapse:collapse}
th,td{padding:8px 12px;text-align:right;border-bottom:1px solid #284448}th:first-child,td:first-child{text-align:left}
th{color:#aac5cc;font-size:13px}section p{margin:12px 0 0}h2{font-size:22px;margin:24px 0 5px}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:12px 0}
figure{margin:0;min-width:0}img{width:100%;display:block;aspect-ratio:1.6;object-fit:cover;border-radius:8px}
figure:first-child img{outline:2px solid #72edc5;outline-offset:-2px}
figcaption{padding:8px 0 0;font-size:14px}small{display:block;overflow-wrap:anywhere}
footer{font-size:13px}summary{cursor:pointer}aside{font-size:14px}
@media(max-width:800px){.grid{grid-template-columns:1fr 1fr}article,section{padding:12px}figcaption{font-size:12px}}
</style><header><b>GeoAI</b><span>09 &nbsp; / &nbsp; REFERENCE SEARCH</span></header>""",
        f"<h1>{n:,} reference photos</h1><p>{len(archives)} training archive(s) · "
        f"{len(rows):,} Test 04 queries · {report['bank']['country_codes']} country and territory codes</p>",
        "<section><table><tr><th>Method</th><th>GeoScore ↑</th><th>Median error ↓</th>"
        "<th>Within 25 km</th><th>Within 200 km</th></tr>",
    ]
    for k, m in metrics.items():
        html.append(
            f"<tr><td>{LABELS[k]}</td><td>{m['geoscore']:,.2f}</td><td>{m['median_km']:,.2f} km</td>"
            f"<td>{m['within_25km_pct']:.2f}%</td><td>{m['within_200km_pct']:.2f}%</td></tr>"
        )
    html.append("</table>")
    for k, d in report["paired"].items():
        a, b = k.split("_vs_")
        lo, hi = d["bootstrap_95_pct"]
        html.append(
            f"<p>{LABELS[a]} vs {LABELS[b]} · <b>{d['geoscore_delta']:+.2f}</b> GeoScore · "
            f"paired 95% interval [{lo:+.2f}, {hi:+.2f}] · {d['gained_25km']} gained and "
            f"{d['lost_25km']} lost within 25 km</p>"
        )
    html.append(
        "</section><details><summary>How the comparison works</summary><p>All methods use the same queries. "
        "Each retrieval method gives visual matches 20% of the vote and keeps 80% for feature fusion. "
        "The search considers at most one photo from each camera sequence among its 12 neighbors. "
        "The intervals resample camera sequences. An interval spanning zero leaves the sign uncertain. "
        "These Test 04 results are exploratory.</p></details>"
    )
    html.append(
        f"<h2>Inside {escape(LABELS[last])}</h2><p>Up to three of the closest visual matches per query. "
        "Examples alternate large improvements and setbacks relative to fusion, then follow sample order. "
        "Cosine similarity measures visual resemblance. Distances are errors from the known location.</p>"
    )
    with zipfile.ZipFile(RAW / ARCHIVE) as z:
        for i in selected:
            rec = records[i]
            errors = rec["error_km"]
            delta = errors["fusion"] - errors[last]
            status = (
                "Same error to 0.05 km"
                if abs(delta) < 0.05
                else (f"{abs(delta):,.1f} km " + ("closer" if delta > 0 else "farther away"))
            )
            style = "up" if delta > 0.05 else "down" if delta < -0.05 else ""
            html.append(
                f"<article><aside><b>Test 04 · {int(rec['id'])}</b>"
                f'<b class="{style}">{status}</b></aside><div class="grid">'
            )
            with read_image(z, rows[i][1]) as im:
                html.append(
                    picture(
                        thumbnail(im),
                        "Query photo",
                        f"Actual · {rows[i][2]:.3f}°, {rows[i][3]:.3f}°",
                    )
                )
            for item in rec["matches"]:
                src, shard, country = thumbs[int(item["id"])]
                html.append(
                    picture(
                        src,
                        f"{country or '—'} · cosine {item['cosine']:.3f}",
                        f"ZIP {shard:02} · {item['id']}",
                    )
                )
            html.append(
                "</div><aside>"
                + "".join(f"<span>{LABELS[k]} &nbsp; {d:,.1f} km</span>" for k, d in errors.items())
                + "</aside></article>"
            )
    html.append(
        '<footer>Resized and cropped from <a href="https://huggingface.co/datasets/osv5m/osv5m">'
        "OpenStreetView-5M</a> by Astruc et al. Image adaptations use "
        '<a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.</footer></html>'
    )
    tmp = path.with_suffix(".html.tmp")
    tmp.write_text("".join(html), encoding="utf-8")
    tmp.replace(path)
