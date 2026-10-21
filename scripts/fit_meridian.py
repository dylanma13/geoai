"""Rebuild the Step 21 model on separate training folds. Never update the installed files."""

import json

import numpy as np
import torch

from ml.inference import atlas, balanced, compass, engine, meridian, precision, regional
from scripts import combine, fit_atlas, fit_compass, fit_precision, fit_regional, step21
from scripts.benchmark import save
from scripts.demo_runtime import digest

# Random seed, fraction with contributor matches blocked, width, policy loss, penalty.
TRIALS = [
    (101, 0.08, 48, False, 0.03),
    (151, 0.13, 48, True, 0.03),
    (311, 0.04, 48, False, 0.03),
    (501, 0.07, 48, True, 0.03),
    (615, 0.15, 48, False, 0.03),
    (617, 0.125, 48, True, 0.03),
    (14, 0.06, 72, True, 0.014),
    (711, 0.18, 72, False, 0.014),
    (941, 0.095, 72, True, 0.014),
    (54, 0.0, 48, False, 0.04),
    (85, 0.02, 48, True, 0.04),
    (9, 0.0, 48, True, 0.04),
]
CYCLE = 11
BONUS = 0.06


def plan(allowed):
    ids = torch.where(allowed)[0]
    fit = ids[(ids < 5376) | (ids >= 6656)]
    held = torch.arange(5376, 6656)
    folds = torch.randperm(len(fit), generator=torch.Generator().manual_seed(1107)) % 5
    return [(fit[folds == i], fit[folds != i]) for i in range(5)] + [(held, fit)]


@torch.no_grad()
def construct(base, tuned, x, rows, allowed, groups, extra=None):
    y = torch.tensor([r[2:4] for r in rows], dtype=torch.float64)
    cells = torch.tensor([r[4] for r in rows])
    pieces = []
    for z in x.split(64):
        b, t = [balanced.rank(m, z)[0] for m in (base, tuned)]
        pieces.append(regional.rank(base, tuned, z, b, t))
    reg = tuple(torch.cat([v["regional"][i] for v in pieces]) for i in range(4))
    ad = torch.cat([v["adaptive"] for v in pieces])
    blocks = []
    for k, (queries, refs) in enumerate(plan(allowed)):
        if {rows[q][6] for q in queries} & {rows[r][6] for r in refs}:
            raise ValueError("Overlapping camera sequences.")
        bank = meridian.unpack(meridian.pack(tuned, x[refs], y[refs], groups[refs], cells[refs]))
        if extra is not None:
            side = meridian.extend(meridian.extra_pack(tuned, x[refs], extra[refs]), bank)
        out = [[], []]
        for q in queries.split(80):
            desc = compass.describe(tuned, x[q])
            if extra is None:
                sims = meridian.similarities(tuned, x[q], desc, bank)
                prepare = meridian.prepare
            else:
                sims = meridian.enriched(tuned, x[q], extra[q], desc, bank, side)
                prepare = meridian.evidence
            for j in range(1 if k == 5 else 2):
                mask = groups[q, None] == groups[refs] if j else None
                p, r, near, ix, _ = prepare(tuple(a[q] for a in reg), ad[q], sims, bank, mask)
                out[j].append((p, r, near, refs[ix]))
        blocks.append(
            (queries, [tuple(torch.cat(v) for v in zip(*b, strict=True)) for b in out if b])
        )
        print(f"Completed fold {k + 1}/6", flush=True)
        del bank
    return blocks, reg, ad, y, cells


def refit(blocks, reg, groups, y, trials=TRIALS, cycle=CYCLE):
    if not 1 <= cycle <= 15:
        raise ValueError("Checkpoint cycle must be between 1 and 15.")
    parts = []
    queries = torch.cat([b[0] for b in blocks[:5]])
    local = tuple(v[queries] for v in reg)
    for seed, rate, width, policy, penalty in trials:
        torch.manual_seed(seed)
        mixed = []
        for _, (a, b) in blocks[:5]:
            mask = torch.rand(len(a[0])) < rate
            piece = [v.clone() for v in a]
            for v, w in zip(piece, b, strict=True):
                v[mask] = w[mask]
            mixed.append(piece)
        ids = torch.cat([p[3] for p in mixed])
        inputs, _, km, config = fit_atlas.tensors(mixed, local, groups, y[queries], len(queries))
        columns = inputs[0].size(-1)
        source = groups[queries, None] == groups[ids]

        def record(net, epoch):
            if epoch == cycle:
                parts.append(
                    dict(
                        seed=seed,
                        cycle=epoch,
                        width=width,
                        cfg=config,
                        cols=columns,
                        weights={k: v.tolist() for k, v in net.state_dict().items()},
                    )
                )

        fit_compass.train(
            inputs, km, len(queries), seed, 15, width, record, penalty, source, policy
        )
        print(f"Completed voter {len(parts)}/{len(trials)}", flush=True)
        del inputs
    return parts


@torch.no_grad()
def calibrate(parts, held, reg, groups, y, ad, x):
    q, [(p, r, matched, ix)] = held
    src = groups[ix]
    same = (src[:, :, None] == src[:, None, :]).float()
    g = tuple(v[q] for v in reg)
    out = atlas.distribution(g, (p, r, matched, ix, same), meridian.load_voters(parts), BONUS)
    result = compass.adjust(out)
    hits = precision.km(result[0][:, None], y[q, None])[:, 0, 0] <= 200
    signal = precision.indicators(result, ad[q], g, x[q])
    config = dict(
        format=1,
        epoch=2,
        bonus=BONUS,
        references=8604,
        models=parts,
        reference_id_hash=fit_compass.REFERENCE_HASH,
        coverage=fit_precision.logistic(signal, hits),
    )
    return config, result


@torch.no_grad()
def compact(data, path):
    """Reversibly encode the new signed vectors relative to the Step 20 bank."""
    out = dict(data)
    out["typical"] = compass.unpack(data)[-1].numpy()
    with (
        np.load(compass.BANK, allow_pickle=False) as old,
        np.load(atlas.BANK, allow_pickle=False) as first,
    ):
        if not np.array_equal(data["points"], old["points"]):
            raise ValueError("Compass reference order changed.")
        for j in range(8):
            key = f"ref{j}"
            out[key] = data[key] - old[key]
            if j < 7:
                out[key][: len(first[key])] -= first[key]
    np.savez_compressed(path, **out)
    with np.load(path, allow_pickle=False) as z:
        restored = meridian.restore_data(dict(z))
        if not all(np.array_equal(val, restored[k]) for k, val in data.items()):
            raise ValueError("Reference compression failed verification.")


def main():
    base, tuned, epoch = engine.models()
    if epoch != 2:
        raise ValueError("Verified epoch 2 weights required.")
    archive, rows, allowed, groups, _ = fit_compass.partitions()
    root = step21.DEST / "calibration"
    x = fit_regional.encode(archive, rows, base, root / "views")
    blocks, reg, ad, y, cells = construct(base, tuned, x, rows, allowed, groups)
    parts = refit(blocks, reg, groups, y)
    config, _ = calibrate(parts, blocks[-1], reg, groups, y, ad, x)
    scan = json.loads(meridian.TABLE.read_text(encoding="utf-8"))
    config.update({k: scan[k] for k in ("views", "mix", "deep_weight")})
    del blocks
    if scan.get("extra_models"):
        extra = step21.cached_extras(
            base, archive, rows, root / "extra" / combine.stamp(scan["views"])[:16], scan["views"]
        )
        blocks, reg, ad, y, cells = construct(base, tuned, x, rows, allowed, groups, extra)
        config["extra_models"] = refit(
            blocks, reg, groups, y, TRIALS[:6], scan["extra_models"][0]["cycle"]
        )
        del blocks
    dest = root / combine.stamp(config)[:16]
    dest.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        data = meridian.pack(tuned, x[allowed], y[allowed], groups[allowed], cells[allowed])
        if "extra_models" in config:
            data.update(meridian.extra_pack(tuned, x[allowed], extra[allowed]))
        compact(data, dest / "meridian.npz")
    config.update(
        sha256=digest(dest / "meridian.npz"),
        atlas_sha256=digest(atlas.BANK),
        compass_sha256=digest(compass.BANK),
    )
    save(dest / "meridian.json", config)
    print("Separate calibration saved to", dest)


if __name__ == "__main__":
    main()
