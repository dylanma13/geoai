"""Step 15. Verify GeoAI's new image-only ranking and compare the same queries.

check          Run one image through the real encoder and both prediction paths.
evaluate       Test 00, using the exact Step 14 partition on the user's machine.
audit          Repeat the fixed comparison on the Test 04 subset used in Step 15.
Neither data nor weights are downloaded. Only predictions are cached.
"""
import argparse
from contextlib import closing, nullcontext
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import math
import sqlite3
import time
from zipfile import ZipFile

import numpy as np
import torch

from ml.inference import balanced, engine
from ml.inference.osv5m import get_model, transform
from ml.inference.weights import DIGEST
from ml.training import catalog, holdout
from ml.training.accelerated import AcceleratedEncoder
from ml.training.dataset import read_image
from ml.training.features import CACHE_VERSION
from ml.training.finetune import haversine_km
from ml.views import FUSION_WEIGHT, pixels
from scripts import accelerate, final_eval
from scripts.benchmark import trial, save
from scripts.evaluate import metrics, paired
from scripts.demo_runtime import digest

DEST = catalog.ROOT / 'artifacts' / 'step15'
AUDIT_N = 4096
AUDIT_IDS = '3c86d4125a6565b9d925c6be50d4bdbaf3872c52bca4b54a410fab2ad1ed016c'
LIMIT_KM = 2500


def id_hash(rows):
    raw = ''.join(str(r[0])+'\n' for r in rows).encode('ascii')
    return hashlib.sha256(raw).hexdigest()


def separate(rows):
    """Rebuild camera groups before accessing any model outputs or errors."""
    pool = list(rows)
    random.Random(600).shuffle(pool)
    pilot = pool[:512]
    blocked = {r[6] for r in pilot}
    old = [r for r in pool[512:] if r[6] not in blocked][:2048]
    seen = set(blocked)
    def distinct(items):
        out = []
        for row in items:
            if row[6] not in seen:
                seen.add(row[6])
                out.append(row)
        return out
    validation = distinct(old)[:768]
    audit = distinct(pool[512:])
    random.Random(150031).shuffle(audit)
    return pilot, validation, audit[:AUDIT_N]


def checked(name, size, sha):
    src = catalog.RAW / name
    if not src.is_file() or src.stat().st_size != size or digest(src) != sha:
        raise ValueError(f"Missing or changed data file {src}. No download attempted.")
    return src


def source04():
    for name, (size, sha) in holdout.FILES.items():
        checked(name, size, sha)
    archive = catalog.RAW / holdout.ARCHIVE
    # Only the original checkpoint is used here. No project training data enter.
    rows, _ = holdout.select_rows(catalog.RAW/'test.csv', archive, (set(), set(), set()))
    pilot, val, test = separate(rows)
    if (len(test) != AUDIT_N or id_hash(test) != AUDIT_IDS
            or {r[6] for r in test} & {r[6] for r in pilot+val}):
        raise ValueError("Test 04 sequence or image order changed.")
    return archive, test


def source00():
    state = final_eval.checkpoint()
    exclude = final_eval.exclusions(state['config'])
    archive = checked(final_eval.ARCHIVE, final_eval.SIZE, final_eval.SHA)
    pool, _ = holdout.select_rows(catalog.RAW/'test.csv', archive, exclude)
    rows, _ = final_eval.draw(pool, final_eval.N)
    return archive, rows, state


def visual_input(photo):
    return torch.cat((transform(photo)[None], pixels(photo)), 0)


@torch.inference_mode()
def batch(base, features, tuned=None):
    """No GPS labels, file paths or sequence metadata enter either predictor."""
    if features.ndim != 3 or features.shape[1] != 4 or not torch.isfinite(features).all():
        raise ValueError("Expected four finite visual embeddings.")
    f = (1-FUSION_WEIGHT)*features[:, 0] + FUSION_WEIGHT*features[:, 1:].mean(1)
    output = {'original': engine.rank(base, f)[0],
              'balanced': balanced.rank(base, features)[0]}
    if tuned is not None:
        output['tuned'] = engine.rank(tuned, f)[0]
    return output


def report(rows, points):
    seq = [r[6] for r in rows]
    if not rows or len(set(seq)) != len(rows) or len({r[0] for r in rows}) != len(rows):
        raise ValueError("One photo per sequence is required.")
    target = torch.tensor([r[2:4] for r in rows], dtype=torch.float64)
    errors, summary, comparisons = {}, {}, {}
    for name, a in points.items():
        q = np.asarray(a, dtype=np.float64)
        if q.shape != (len(rows), 2) or not np.isfinite(q).all() or (abs(q)>[90,180]).any():
            raise ValueError("Unexpected prediction coordinates.")
        x = haversine_km(torch.from_numpy(q), target).numpy()
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite GPS errors.")
        errors[name] = x
        summary[name] = dict(metrics(x), over_2500km=int((x>LIMIT_KM).sum()),
                             within_25km=int((x<=25).sum()), within_200km=int((x<=200).sum()))
    new = errors['balanced']
    for name, ref in errors.items():
        if name == 'balanced':
            continue
        stats = paired(ref, new, seq)
        stats.update(large_misses_avoided=int(((ref>LIMIT_KM)&(new<=LIMIT_KM)).sum()),
                     large_misses_added=int(((ref<=LIMIT_KM)&(new>LIMIT_KM)).sum()),
                     over_2500km_change=int((new>LIMIT_KM).sum()-(ref>LIMIT_KM).sum()),
                     p90_delta_km=float(np.percentile(new,90)-np.percentile(ref,90)))
        comparisons['balanced_vs_'+name] = stats
    return {'metrics': summary, 'comparisons': comparisons, 'n': len(rows),
            'sample': id_hash(rows), 'recipe': asdict(balanced.DEFAULT)}, errors


def show(result):
    for name, m in result['metrics'].items():
        print(f"{name:10} | GeoScore {m['geoscore']:.2f} | median {m['median_km']:.2f} km | "
              f"25 km {m['within_25km_pct']:.2f}% | 200 km {m['within_200km_pct']:.2f}% | "
              f"p90 {m['p90_km']:.0f} km | over 2,500 km {m['over_2500km']:,}")
    for key, a in result['comparisons'].items():
        lo, hi = a['bootstrap_95_pct']
        print(f"{key} | {a['geoscore_delta']:+.2f} | paired 95% interval [{lo:+.2f}, {hi:+.2f}] "
              f"| 25 km {a['gained_25km']} gained, {a['lost_25km']} lost "
              f"| large misses {a['over_2500km_change']:+d}")


def write(folder, rows, points, settings):
    result, errors = report(rows, points)
    result['run'] = settings
    tmp = folder/'predictions.tmp'
    with tmp.open('w', newline='', encoding='utf-8') as stream:
        w = csv.writer(stream)
        w.writerow(['photo_id', 'true_lat', 'true_lon'] +
                   [f'{k}_{field}' for k in points for field in ('lat', 'lon', 'km')])
        for i, row in enumerate(rows):
            w.writerow([row[0], *row[2:4]] +
                       [v for k in points for v in (*points[k][i], errors[k][i])])
    tmp.replace(folder/'predictions.csv')
    save(folder/'report.json', result)
    show(result)
    print('Report saved to', folder/'report.json')
    return result


def valid(blob, n):
    if not isinstance(blob, bytes) or len(blob) != n*16:
        raise ValueError('Invalid cached row size.')
    coords = np.frombuffer(blob, dtype='<f8').reshape(n, 2)
    if not np.isfinite(coords).all() or (abs(coords)>[90,180]).any():
        raise ValueError('Invalid coordinates in cache.')
    return coords


@torch.inference_mode()
def scan(folder, source, rows, base, tuned, encoder, run_key):
    names = ['original', 'balanced'] + ([] if tuned is None else ['tuned'])
    if not rows or len({r[0] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate sample.")
    with closing(sqlite3.connect(folder/'progress.sqlite3')) as db, ZipFile(source) as archive:
        db.execute('CREATE TABLE IF NOT EXISTS outputs(id INTEGER PRIMARY KEY, raw BLOB, checksum BLOB)')
        def check(ident, blob):
            return hashlib.sha256(f'{run_key}/{ident}/'.encode()+blob).digest()
        saved = {}
        for ident, blob, stamp in db.execute('SELECT id,raw,checksum FROM outputs'):
            if check(ident, blob) != stamp:
                raise ValueError('Step 15 cache mismatch. Preserve the folder for review.')
            saved[ident] = valid(blob, len(names))
        if saved.keys() - {r[0] for r in rows}:
            raise ValueError('Unexpected image in cache.')
        started = time.monotonic()
        fresh = 0
        print(f'Resuming with {len(saved):,}/{len(rows):,} photos already scored.', flush=True)
        for row in rows:
            ident = row[0]
            if ident in saved:
                continue
            with read_image(archive, row[1]) as image:
                x = encoder.encode(visual_input(image)).cpu().float()
            if x.shape != (4,1024):
                raise ValueError('Encoder output mismatch.')
            out = batch(base, x[None], tuned)
            blob = torch.stack([out[k][0] for k in names]).double().numpy().astype('<f8').tobytes()
            saved[ident] = valid(blob, len(names))
            db.execute('INSERT INTO outputs VALUES (?,?,?)', (ident, blob, check(ident, blob)))
            fresh += 1
            if fresh % 8 == 0 or fresh == 1:
                db.commit()
            if fresh == 1 or fresh % 64 == 0 or len(saved) == len(rows):
                elapsed = time.monotonic() - started
                print(f"{len(saved):,}/{len(rows):,} | about {(len(rows)-len(saved))*elapsed/fresh/60:.1f} min left",flush=True)
        db.commit()
        return {k: np.stack([saved[r[0]][i] for r in rows]) for i, k in enumerate(names)}


def run(action, accelerated):
    base = get_model()
    if action == 'check':
        archive = checked(holdout.ARCHIVE, *holdout.FILES[holdout.ARCHIVE])
        with ZipFile(archive) as z, read_image(z, '04/830130287589651.jpg') as photo:
            live = engine.locate(photo)
            with torch.inference_mode():
                output = batch(base, base.encode(visual_input(photo))[None], engine.models()[1])
            for name, value in output.items():
                pin = live[name]['places'][0]
                expected = torch.tensor([[pin['latitude'], pin['longitude']]], dtype=torch.float64)
                gap = haversine_km(value, expected).item()
                if not math.isfinite(gap) or gap > .01:
                    raise ValueError('The Explorer and benchmark predictions differ.')
                print(f"{name:10} | distance from Explorer {1000*gap:.2f} m")
        print('GeoAI Step 15 check passed. No model weights changed.')
        return
    profile = accelerate.selected() if accelerated else None
    if accelerated and not profile:
        raise ValueError('No qualified OpenVINO profile found. Omit --accelerated to run on CPU.')
    state = None
    if action == 'audit':
        source, rows = source04()
    else:
        source, rows, state = source00()
        if profile and accelerate.cache_key(profile) != state['config']['run']:
            raise ValueError('GPU qualification differs from the verified run.')
    tuned = engine.tuned_model(base, state) if state else None
    settings = dict(archive=source.name, checkpoint=digest(engine.EXPORT) if state else None,
                    encoder=CACHE_VERSION, weights=DIGEST, recipe=asdict(balanced.DEFAULT),
                    inference=digest(Path(balanced.__file__)), runner=digest(Path(__file__)),
                    device=profile or 'PyTorch CPU', torch=str(torch.__version__), sample=id_hash(rows))
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    folder = DEST / ('test04' if action == 'audit' else 'test00') / key[:16]
    folder.mkdir(exist_ok=True, parents=True)
    print(f"Test {source.stem} | {len(rows):,} sequences | results in {folder}")
    with closing(sqlite3.connect(folder/'run.lock', timeout=0)) as lock:
        lock.execute('BEGIN EXCLUSIVE')
        save(folder/'settings.json', settings)
        with (AcceleratedEncoder(profile, trial) if profile else nullcontext(base)) as encoder:
            points = scan(folder, source, rows, base, tuned, encoder, key)
        write(folder, rows, points, settings)
    print('Finished. Weights, previous evaluations and the standalone demo remain unchanged.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'audit', 'evaluate'])
    parser.add_argument('--accelerated', action='store_true', help='Use an existing qualified GPU profile for the full run.')
    args = parser.parse_args()
    try:
        run(args.action, args.accelerated)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        raise SystemExit(f'GeoAI accuracy check stopped. {exc}') from exc
