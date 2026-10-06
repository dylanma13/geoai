"""Small offline data inspection reports. No network requests from the page."""

import base64
import html
import json
import random
import zipfile
from collections import Counter
from contextlib import closing
from io import BytesIO

from PIL import Image, ImageOps

from .catalog import DB, PROCESSED, RAW, REVISION, check_version, connect, relative


def summary(write=False):
    with closing(connect(DB, readonly=True)) as db:
        check_version(db)
        counts = Counter()
        archive_numbers = []
        missing = []
        for number, size, stats in db.execute("SELECT shard,size,stats FROM shards ORDER BY shard"):
            archive_numbers.append(number)
            counts.update(json.loads(stats))
            path = RAW / relative(number)
            if not path.exists() or path.stat().st_size != size:
                missing.append(number)
        if missing:
            raise ValueError(
                f"Missing or incomplete archives {missing}. Rerun prepare to restore them."
            )
        countries = dict(
            db.execute("""
            SELECT l.country, count(*) n FROM samples s JOIN labels l USING(id)
            GROUP BY l.country ORDER BY n DESC,l.country""")
        )
        ncells = db.execute(
            "SELECT count(DISTINCT cell) FROM samples JOIN labels USING(id)"
        ).fetchone()[0]
        invalid = db.execute("SELECT invalid FROM metadata").fetchone()[0]
        nlabels = db.execute("SELECT COUNT(*) FROM labels").fetchone()[0]
    kept = counts["train"] + counts["val"]
    skipped = sum(counts.values()) - kept
    report = dict(
        revision=REVISION,
        archives=archive_numbers,
        labels=nlabels,
        invalid_metadata=invalid,
        counts=dict(counts),
        usable=kept,
        skipped=skipped,
        cells=ncells,
        countries=countries,
    )
    print(f"Training archives: {len(archive_numbers)} | Indexed metadata rows: {nlabels:,}")
    print(
        f"Usable photos: {kept:,} | Train: {counts['train']:,} | Validation: {counts['val']:,} | Excluded: {skipped:,}"
    )
    print(
        f"Countries/territories with codes: {sum(bool(k) for k in countries)} | Geocells: {ncells:,}"
    )
    if skipped:
        print("Exclusion counts:", {k: v for k, v in counts.items() if k not in ("train", "val")})
    print(
        "Top country codes:",
        ", ".join(f"{k or 'unknown'} {v:,}" for k, v in list(countries.items())[:8]),
    )
    if write:
        dest = PROCESSED / "summary.json"
        dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def preview():
    report = summary(write=True)
    if not report["archives"]:
        raise ValueError("No archives available for preview.")
    cards = []
    with closing(connect(DB, readonly=True)) as db:
        rng = random.Random(26)
        shards = rng.sample(report["archives"], min(3, len(report["archives"])))
        for shard in shards:
            with zipfile.ZipFile(RAW / relative(shard)) as z:
                for val in (0, 1):
                    options = db.execute(
                        """SELECT s.id,member,lat,lon,country,cell
                        FROM samples s JOIN labels l USING(id) WHERE s.shard=? AND s.val=?
                        ORDER BY s.ordinal""",
                        (shard, val),
                    ).fetchall()
                    for ident, member, lat, lon, code, cell in rng.sample(
                        options, min(6 // len(shards), len(options))
                    ):
                        buf = BytesIO()
                        with Image.open(BytesIO(z.read(member))) as im:
                            out = ImageOps.exif_transpose(im).convert("RGB")
                            out.thumbnail((480, 300))
                            out.save(buf, format="JPEG", quality=83)
                        photo = base64.b64encode(buf.getvalue()).decode("ascii")
                        tag = "Validation" if val else "Train"
                        cards.append(f"""<article><img alt="Street photo {ident}" src="data:image/jpeg;base64,{photo}">
                        <div><b>{html.escape(code or "Unknown")} · {lat:.4f}°, {lon:.4f}°</b>
                        <span class="v{val}">{tag}</span>
                        <p>Cell {cell} · ID {ident}</p></div></article>""")
    stats = report["counts"]
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>GeoAI · Dataset preview</title>
    <style>
    body{margin:0;background:#0e1020;color:#f5f3ff;font:16px/1.5 system-ui}
    main{max-width:1100px;margin:auto;padding:40px 4%}h1{font-size:2rem;margin:0}
    section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:16px;margin:24px 0}
    article{border:1px solid #343856;border-radius:14px;overflow:hidden;background:#1c2036}
    img{width:100%;aspect-ratio:1.6;object-fit:contain;display:block;background:#101423}
    div{padding:12px}b{font-size:14px}span{font-size:13px;float:right;color:#8feadf}.v1{color:#d7b7ff}
    p{color:#bfc5d8;font-size:14px;margin:6px 0}strong{color:#91e8db}
    </style><main><h1>GeoAI · Dataset preview</h1>"""
    page += f"""<p><strong>{report["usable"]:,} photos</strong> · {stats.get("train", 0):,} training ·
        {stats.get("val", 0):,} validation · {report["cells"]:,} geographic cells</p>
        <p>Source labels in latitude, longitude order. These are examples for local inspection.</p>
        <section>{"".join(cards)}</section><p>OpenStreetView-5M · Astruc et al. · Mapillary contributors.
        For local review only. See the original records for contributor credit and terms before sharing.</p></main></html>"""
    out = PROCESSED / "preview.html"
    out.write_text(page, encoding="utf-8")
    print(f"Open {out}")
