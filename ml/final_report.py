"""Portable, offline results page for the fixed Step 14 evaluation."""

from html import escape
import json

NAMES = {"single": "Single view", "original": "Original fusion", "tuned": "Tuned fusion"}


def interpretation(delta):
    lo, hi = delta["bootstrap_95_pct"]
    if lo > 0:
        return "The paired interval favors the tuned model on this sample."
    if hi < 0:
        return "The paired interval favors the original model on this sample."
    return "The interval includes zero. This sample does not establish a clear GeoScore winner."


def copy(report):
    cfg = report["config"]
    old, new = (report["metrics"][name] for name in ("original", "tuned"))
    delta = report["comparisons"]["tuning"]
    lo, hi = delta["bootstrap_95_pct"]
    return f"""# GeoAI | Location estimation from one photo

I built a local app that estimates where a street or landscape photo was taken. It combines four views of the same image, ranks possible locations and displays the result on a globe. The location model ignores GPS tags. Object detection and sign reading provide optional visual clues.

I adapted the geographic prediction layers of the pretrained OSV-5M model using {cfg["training"]:,} training images. I selected epoch {cfg["epoch"]} using validation data. I evaluated both versions on {report["images"]:,} OSV-5M Test 00 images from distinct camera sequences. The sample covered {report["countries"]} country and territory codes.

| Metric | Original fusion | Tuned fusion |
| --- | ---: | ---: |
| Mean GeoScore out of 5,000 | {old["geoscore"]:.2f} | {new["geoscore"]:.2f} |
| Median error | {old["median_km"]:.1f} km | {new["median_km"]:.1f} km |
| Within 25 km | {old["within_25km_pct"]:.2f}% | {new["within_25km_pct"]:.2f}% |
| Within 200 km | {old["within_200km_pct"]:.2f}% | {new["within_200km_pct"]:.2f}% |

The tuned model changed mean GeoScore by {delta["geoscore_delta"]:+.2f} points. The paired 95% bootstrap interval was [{lo:+.2f}, {hi:+.2f}]. {interpretation(delta)}

I screened for overlap with the five local training and validation archives and earlier Test 04 photos using IDs, camera sequences and exact image bytes. Similar scenes can remain, and I cannot verify every image used during pretraining. This sample gives each selected sequence one photo. Results may differ for personal uploads or other image sources.

Encoder used for evaluation — {report["device"]}. The standalone demo runs locally on CPU.

Data and pretrained model from [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) by Astruc et al. Map and place names from Natural Earth.
"""


def page(report, errors):
    cfg = report["config"]
    delta = report["comparisons"]["tuning"]
    lo, hi = delta["bootstrap_95_pct"]
    rows = []
    curves = []
    for name, label in NAMES.items():
        values = report["metrics"][name]
        rows.append(f"""<tr><th>{label}</th><td>{values["geoscore"]:,.2f}</td>
        <td>{values["median_km"]:,.1f} km</td><td>{values["within_25km_pct"]:.2f}%</td>
        <td>{values["within_200km_pct"]:.2f}%</td><td>{values["p90_km"]:,.0f} km</td></tr>""")
        curves.append(
            f'<div class="bar {name}"><span>{label}</span><div><i></i></div><b></b></div>'
        )
    numbers = json.dumps(
        [[float(d) for d in errors[k]] for k in NAMES], allow_nan=False, separators=(",", ":")
    )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GeoAI · Evaluation</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#08131d;color:#edfbf8;font:16px/1.55 "Segoe UI",Arial,sans-serif}}
main{{width:min(1080px,92%);margin:36px auto}}header,.line{{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}}
header{{padding-bottom:18px;border-bottom:1px solid #2b4351}}strong{{font-size:25px;letter-spacing:-1px}}em,.tuned b{{font-style:normal;color:#76e8c7}}
h1,h2,p{{margin:0}}h1{{font-size:clamp(32px,4.2vw,56px);letter-spacing:-.05em;line-height:1.15;margin:30px 0 10px}}
h2{{font-size:21px}}p,small,summary{{color:#abc1cb}}p{{margin-top:8px}}small{{font-size:14px}}
section{{background:#10212e;border:1px solid #233d4c;border-radius:18px;padding:23px;margin:20px 0}}
table{{border-collapse:collapse;width:100%;text-align:right;white-space:nowrap}}th,td{{padding:13px 10px;border-bottom:1px solid #263e4e}}
th:first-child{{text-align:left}}thead th{{color:#a3bbca;font-size:14px}}tbody tr:last-child{{color:#84edce}}
.scroll{{overflow:auto;margin-bottom:14px}}button{{font:inherit;background:#193442;border:1px solid #3b5867;padding:7px 12px;color:white;border-radius:9px;cursor:pointer}}
button[aria-pressed=true]{{background:#75edc9;color:#062421}}.bar{{display:grid;grid-template-columns:145px 1fr 79px;gap:12px;margin:16px 0;align-items:center}}
.bar div,.bar i{{display:block;height:13px;background:#263b48;border-radius:6px}}.bar i{{background:#8598ae}}.bar b{{text-align:right}}
.tuned i{{background:#75edc9}}.original i{{background:#71b5f2}}summary{{cursor:pointer}}
@media(max-width:650px){{main{{margin:18px auto}}section{{padding:15px}}.bar{{grid-template-columns:102px 1fr 62px;font-size:13px;gap:8px}}button{{font-size:13px;padding:6px}}}}
</style><main><header><strong>Geo<em>AI</em></strong><small>OSV-5M &nbsp; / &nbsp; TEST 00 &nbsp; / &nbsp; EPOCH {cfg["epoch"]}</small></header>
<h1>{report["images"]:,} photos from distinct sequences</h1>
<p>{report["countries"]} country and territory codes · {cfg["training"]:,} photos used for fine-tuning · {escape(report["device"])}</p>
<section><div class="scroll"><table><thead><tr><th>Method</th><th>GeoScore ↑</th><th>Median error ↓</th><th>Within 25 km</th><th>Within 200 km</th><th>90th percentile ↓</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<h2>Tuning changed GeoScore by <em>{delta["geoscore_delta"]:+.2f}</em> points</h2>
<p>Paired 95% interval [{lo:+.2f}, {hi:+.2f}]. {interpretation(delta)} At 25 km, tuning brought {delta["gained_25km"]} predictions into range and moved {delta["lost_25km"]} out of range.</p></section>
<section><div class="line"><h2>Share within <em id="range">200 km</em></h2><div id="filters"></div></div>
<div id="bars" aria-live="polite">{"".join(curves)}</div>
<small>The bars count pins within the selected distance of the recorded GPS location.</small></section>
<details><summary>How the evaluation works</summary>
<p>We selected one image per sequence using fixed ordering keys before scoring. The eligible pool had {report["eligible_images"]:,} images in {report["eligible_sequences"]:,} sequences. We screened the project catalog and Test 04 for matching IDs, sequences and exact bytes. Nearby scenes can still overlap and the pretraining history is outside this check.</p>
<p>Single view uses the pretrained model’s top cell. Both fusion methods use the same four views and geographic vote. Only the location layers differ between them. The app’s optional text and object clues leave the pin unchanged.</p>
<p>GeoScore averages 5,000 × exp(−distance in km / 1,492.7). The interval uses 2,000 paired bootstrap samples. The 90th percentile is the distance that covers 90% of the predictions.</p></details>
<p><small>Data and model · OpenStreetView-5M, Astruc et al. &nbsp; / &nbsp; Results generated locally.</small></p></main>
<script>
const vals={numbers};
const controls=document.getElementById('filters');
function display(r){{
 document.getElementById('range').textContent=r.toLocaleString()+' km';
 for(const btn of controls.children)btn.setAttribute('aria-pressed',String(Number(btn.value)===r));
 document.querySelectorAll('.bar').forEach((bar,i)=>{{
 const n=vals[i].filter(x=>x<=r).length, p=100*n/vals[i].length;
 bar.querySelector('i').style.width=p+'%';
 bar.querySelector('b').textContent=p.toFixed(2)+'%';
 bar.title=n.toLocaleString()+' out of '+vals[i].length.toLocaleString();
 }});
}}
for(const k of [1,25,200,750,2500]){{
 const btn=document.createElement('button');btn.value=k;btn.textContent=k.toLocaleString()+' km';
 btn.onclick=()=>display(k);controls.append(btn);
}}
display(200);
</script></html>"""


def write(folder, report, errors):
    for name, content in (("results.html", page(report, errors)), ("portfolio.md", copy(report))):
        temp = folder / (name + ".tmp")
        temp.write_text(content, encoding="utf-8")
        temp.replace(folder / name)
