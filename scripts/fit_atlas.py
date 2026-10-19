"""Calibrate the optional Atlas prediction from earlier Test 04 development photos."""

import torch
from ml.inference import atlas as at, precision as pr


def standardized(v, count):
    mean = v[:count].mean((0, 1))
    std = v[:count].std((0, 1)).clamp_min(0.01)
    return ((v - mean) / std).clamp(-6, 6), [mean.tolist(), std.tolist()]


def tensors(blocks, reg, cid, y, count, limit=32):
    p, r, matches, ix = [torch.cat(v) for v in zip(*blocks, strict=True)]
    pts, mass = reg[1], reg[3]
    top = mass.topk(limit, 1).indices
    q = torch.arange(len(p))[:, None]
    coords = torch.cat([pts[q, top], matches], 1)
    p, pstat = standardized(p, count)
    r, rstat = standardized(r[q, top], count)
    k = at.kernel(coords)
    km = pr.km(y[:, None], coords)[:, 0]
    group = cid[ix]
    same = (group[:, :, None] == group[:, None, :]).float()
    return (p, r, mass[q, top], k, same), coords, km, dict(p=pstat, r=rstat)


def train(inputs, km, count, seed=19, cycles=24, width=40, callback=None, penalty=0.03):
    torch.manual_seed(seed)
    model = at.Mixer(inputs[0].size(-1), inputs[1].size(-1), width)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.075)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cycles, eta_min=0.00055)
    truth = (-km / 1492.7).exp()
    small = (-km / 100).exp()
    ref_km = km[:, inputs[1].size(1) :]
    # A secondary objective rewards agreement with nearby reference photos.
    target = (-ref_km / 450).exp()
    for cycle in range(1, cycles + 1):
        model.train()
        for i in torch.randperm(count).split(128):
            batch = [v[i] for v in inputs]
            opt.zero_grad()
            prob, raw = model(*batch)
            energy = (prob * (at.support(batch[3], prob) - 2 * truth[i])).sum(1)
            local = (prob * (at.support(batch[3].pow(15), prob) - 2 * small[i])).sum(1)
            near = ((prob * truth[i]).sum(1) + 1e-7).log()
            score = ((raw.softmax(1) * target[i]).sum(1) + 0.005).log()
            loss = (energy + 0.12 * local - 0.055 * near - penalty * score).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if callback:
            callback(model.eval(), cycle)
    return model.eval()


def partitions():
    """Reconstruct the earlier folds, the 1,280 calibration cases and 384 check cases."""
    import csv
    import random
    from ml.training import catalog, holdout
    from scripts import accuracy, fit_precision

    archive, dev, _, blocked = fit_precision.source()
    pool, _ = holdout.select_rows(catalog.RAW / "test.csv", archive, (set(), set(), set()))
    random.Random(600).shuffle(pool)
    skip = {r[6] for r in pool[:512]}
    earlier = [r for r in pool[512:] if r[6] not in skip][:2048]
    skip.update(r[6] for r in earlier)
    rest = []
    for row in pool[512:]:
        if row[6] not in skip:
            rest.append(row)
            skip.add(row[6])
    random.Random(150031).shuffle(rest)
    rows = dev + rest[4096:5376]
    check = rest[5376:5760]
    if (
        accuracy.id_hash(rows) != "efe142fc7226822806748d870e6726745a0ebeaf4277c525b492a906dc65c316"
        or accuracy.id_hash(check)
        != "2ed27b93f24f2264c8af48e92bd6938cb15b28c59582ee353d713d14def210ac"
        or {r[6] for r in rows}.intersection(r[6] for r in check)
    ):
        raise ValueError("Unexpected Step 19 partition.")
    keys = {str(r[0]) for r in rows}
    with (catalog.RAW / "test.csv").open(encoding="utf-8-sig") as f:
        src = {
            r["id"]: r["creator_id"] or "unknown" + r["sequence"]
            for r in csv.DictReader(f)
            if r["id"] in keys
        }
    unique = {k: i for i, k in enumerate(sorted(set(src.values())))}
    groups = torch.tensor([unique[src[str(r[0])]] for r in rows])
    allowed = torch.zeros(len(rows), dtype=torch.bool)
    allowed[fit_precision.indices(rows, [True] * len(rows), blocked)] = True
    if (
        accuracy.id_hash([r for i, r in enumerate(rows) if allowed[i]])
        != "1151d04c4f19349090349950b44364cbe0a808d28513ddf19d6cca9912f518d0"
    ):
        raise ValueError("Changed Atlas reference set.")
    return archive, rows, allowed, groups, check


@torch.no_grad()
def folds(base, tuned, rows, allowed, groups, x):
    from ml.inference import balanced, regional

    y = torch.tensor([r[2:4] for r in rows], dtype=torch.float64)
    parts = []
    for z in x.split(64):
        b, t = [balanced.rank(m, z)[0] for m in (base, tuned)]
        parts.append(regional.rank(base, tuned, z, b, t))
    reg = tuple(torch.cat([h["regional"][i] for h in parts]) for i in range(4))
    ad = torch.cat([h["adaptive"] for h in parts])
    desc = at.describe(tuned, x)

    def pack(i):
        return at.pack([d[i] for d in desc], y[i], groups[i])

    fold = torch.tensor(
        [sum(i >= j for j in (1280, 2304, 3328, 4352, 5376)) for i in range(len(x))]
    )
    blocks = []
    stressed = []
    for j in range(6):
        qids = torch.where(fold == j)[0]
        refs = torch.where((fold != j) & (fold < 5) & allowed)[0]
        if {rows[i][6] for i in qids} & {rows[i][6] for i in refs}:
            raise ValueError("Camera sequence crosses folds.")
        bank = at.unpack(pack(refs))
        for stress in [False, True] if j < 5 else [False]:
            batch = []
            for q in qids.split(96):
                reject = groups[q, None] == groups[refs] if stress else None
                p, r, near, ix, _ = at.prepare(
                    tuple(v[q] for v in reg), ad[q], tuple(v[q] for v in desc), bank, reject
                )
                batch.append((p, r, near, refs[ix]))
            (stressed if stress else blocks).append(
                [torch.cat(v) for v in zip(*batch, strict=True)]
            )
    return blocks, stressed, reg, ad, y, pack(torch.where(allowed)[0])


def fit(base, tuned, rows, allowed, groups, x):
    from scripts import fit_precision

    normal, stress, reg, ad, y, bank = folds(base, tuned, rows, allowed, groups, x)
    count = 5376
    config = dict(format=1, epoch=2, bonus=0.17, references=int(allowed.sum()), models=[])
    for seed, rate in ((41, 0.22), (89, 0.14)):
        torch.manual_seed(seed)
        blocks = []
        for a, b in zip(normal[:5], stress, strict=True):
            replace = torch.rand(len(a[0])) < rate
            block = [v.clone() for v in a]
            for u, v in zip(block, b, strict=True):
                u[replace] = v[replace]
            blocks.append(block)
        batch, coords, km, cfg = tensors(
            blocks, tuple(v[:count] for v in reg), groups, y[:count], count
        )

        # Repeat the original 12-cycle learning-rate schedule, retaining cycle nine.
        def retain(model, cycle):
            if cycle == 9:
                config["models"].append(
                    dict(cfg=cfg, weights={k: v.tolist() for k, v in model.state_dict().items()})
                )

        train(batch, km, count, seed, 12, 40, retain)
        del batch, coords, km
    p, r, matches, ix = normal[5]
    src = groups[ix]
    same = (src[:, :, None] == src[:, None]).float()
    regional = tuple(v[count:] for v in reg)
    result = at.distribution(
        regional, (p, r, matches, ix, same), at.build_models(config), config["bonus"]
    )
    hits = pr.km(result[0][:, None], y[count:, None])[:, 0, 0] <= 200
    config["coverage"] = fit_precision.logistic(
        pr.indicators(result, ad[count:], regional, x[count:]), hits
    )
    return config, bank


def main():
    import numpy as np
    from ml.inference import engine
    from scripts import combine, fit_regional, step19
    from scripts.demo_runtime import digest
    from scripts.benchmark import save

    base, tuned, epoch = engine.models()
    if epoch != 2:
        raise ValueError("Verified epoch 2 weights required.")
    archive, rows, allowed, groups, _ = partitions()
    dest = step19.DEST / "calibration"
    x = fit_regional.encode(archive, rows, base, dest)
    cfg, bank = fit(base, tuned, rows, allowed, groups, x)
    folder = dest / combine.stamp(cfg)[:16]
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "atlas.npz", **bank)
    cfg["sha256"] = digest(folder / "atlas.npz")
    save(folder / "atlas.json", cfg)
    print("Separate Atlas calibration saved to", folder)


if __name__ == "__main__":
    main()
