"""Rebuild the Step 20 vote and reference set separately from the installed model."""

import csv
import random

import numpy as np
import torch

from ml.inference import atlas as at, compass as cp, precision as pr
from ml.training import catalog, holdout
from scripts import accuracy, fit_atlas, fit_precision

TRAIN = 5376
CALIBRATION = 1280
FULL = 7040
REFERENCE_HASH = "b1acde46d6becc5a0afbf223a6bb567643c426c44d17a18f7fdd515eff5d0bba"


def partitions():
    archive, dev, _, _, previous = fit_atlas.partitions()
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
    check = rest[5760:6080]
    used = {r[6] for r in dev + previous + check}
    extra = []
    for r in earlier + rest[6080:]:
        if r[6] not in used:
            used.add(r[6])
            extra.append(r)
    rows = dev + previous + extra
    if (
        len(dev) != TRAIN + CALIBRATION
        or len(dev + previous) != FULL
        or accuracy.id_hash(extra)
        != "4a0236ca58259b0b954443c990fd31d1727cc9fc486f4be84d344eac6e7a7031"
        or accuracy.id_hash(check)
        != "d43597e62582708aea2dc501851476ae7baa3ca6b8bb452517cfa3dcf02ae972"
        or {r[6] for r in check}.intersection(r[6] for r in rows)
    ):
        raise ValueError("Unexpected Compass partition.")
    examples = {"4105150892883516", "721245032236530", "432511514521949", "830130287589651"}
    keys = {str(r[0]) for r in rows} | examples
    with (catalog.RAW / "test.csv").open(encoding="utf-8-sig") as f:
        src = {
            r["id"]: (r["creator_id"] or "unknown" + r["sequence"], r["sequence"])
            for r in csv.DictReader(f)
            if r["id"] in keys
        }
    names = {k: i for i, k in enumerate(sorted(set(v[0] for v in src.values())))}
    groups = torch.tensor([names[src[str(r[0])][0]] for r in rows])
    allowed = torch.zeros(len(rows), dtype=torch.bool)
    allowed[fit_precision.indices(rows, [True] * len(rows), {src[k][1] for k in examples})] = True
    if accuracy.id_hash([r for i, r in enumerate(rows) if allowed[i]]) != REFERENCE_HASH:
        raise ValueError("Unexpected Compass references.")
    return archive, rows, allowed, groups, check


def bank(tuned, rows, allowed, groups, x):
    ids = torch.where(allowed)[0]
    y = torch.tensor([r[2:4] for r in rows], dtype=torch.float64)
    cells = torch.tensor([r[4] for r in rows])
    return cp.pack(cp.describe(tuned, x[ids]), y[ids], groups[ids], ids >= FULL, cells[ids])


@torch.no_grad()
def blocks(base, tuned, rows, allowed, groups, x):
    from ml.inference import balanced, regional

    y = torch.tensor([r[2:4] for r in rows], dtype=torch.float64)
    cells = torch.tensor([r[4] for r in rows])
    parts = []
    for z in x.split(64):
        b, t = [balanced.rank(m, z)[0] for m in (base, tuned)]
        parts.append(regional.rank(base, tuned, z, b, t))
    reg = tuple(torch.cat([h["regional"][i] for h in parts]) for i in range(4))
    ad = torch.cat([h["adaptive"] for h in parts])
    desc = cp.describe(tuned, x)
    simple = cp.describe(tuned, x[:, :1].expand(-1, 4, -1))
    fold = torch.tensor(
        [sum(i >= j for j in (1280, 2304, 3328, 4352, 5376)) for i in range(len(x))]
    )
    normal, stress = [], []
    for j in range(6):
        qids = torch.where(fold == j)[0]
        ids = torch.where((fold != j) & (fold < 5) & allowed)[0]
        if {rows[i][6] for i in qids} & {rows[i][6] for i in ids}:
            raise ValueError("Camera sequence crosses folds.")
        # Simulate the single-view fraction in the larger production gallery.
        torch.manual_seed(j + 203)
        single = torch.rand(len(ids)) < 0.19
        d = [
            torch.where(single[:, None], s[ids], u[ids]) for s, u in zip(simple, desc, strict=True)
        ]
        gallery = cp.unpack(cp.pack(d, y[ids], groups[ids], single, cells[ids]))
        batches = [[], []]
        for q in qids.split(96):
            sims = cp.similarities(tuple(v[q] for v in desc), gallery)
            for i, reject in enumerate((None, groups[q, None] == groups[ids])):
                if i and j == 5:
                    continue
                p, r, points, ix, _ = cp.prepare(
                    tuple(v[q] for v in reg), ad[q], sims, gallery, reject
                )
                batches[i].append((p, r, points, ids[ix]))
        for seq, batch in zip((normal, stress), batches, strict=True):
            if batch:
                seq.append([torch.cat(v) for v in zip(*batch, strict=True)])
    return normal, stress, reg, ad, y


def train(
    inputs,
    km,
    count,
    seed=19,
    cycles=24,
    width=40,
    callback=None,
    penalty=0.03,
    aux=None,
    policy_loss=False,
):
    torch.manual_seed(seed)
    model = cp.Voter(inputs[0].size(-1), inputs[1].size(-1), width)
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
            # Additive noise on standardized features discourages brittle thresholds.
            batch[0] = batch[0] + torch.randn_like(batch[0]) * 0.045
            opt.zero_grad()
            prob, (author, nearby, raw) = model(*batch)
            energy = (prob * (at.support(batch[3], prob) - 2 * truth[i])).sum(1)
            local = (prob * (at.support(batch[3].pow(15), prob) - 2 * small[i])).sum(1)
            near = ((prob * truth[i]).sum(1) + 1e-7).log()
            score = ((raw.softmax(1) * target[i]).sum(1) + 0.005).log()
            loss = (energy + 0.12 * local - 0.055 * near - penalty * score).mean()
            if aux is not None:
                # Multi-task pair ranking. A reference in the same group can
                # be on a different continent, so use a weak auxiliary term.
                positive = aux[i].float()
                close = (ref_km[i] < 225).float()

                # Pointwise auxiliary training exposes multiple nearby positives.
                def logistic(logits, labels):
                    return torch.nn.functional.binary_cross_entropy_with_logits(
                        logits, labels, pos_weight=logits.new_tensor(2.0), reduction="none"
                    ).sum(1)

                loss = loss + 0.007 * (logistic(author, positive) + logistic(nearby, close)).mean()
            # Smooth expected score of choosing the top candidate. Learn
            # the ranking directly while retaining distribution calibration.
            utility = at.support(batch[3], prob)
            policy = (utility / 0.058).softmax(1)
            reward = (truth[i] * policy).sum(1)
            if policy_loss:
                loss = loss - 0.24 * reward.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if callback:
            callback(model.eval(), cycle)
    return model.eval()


# Random seed, fraction of queries with same-group matches removed, direct score loss.
TRIALS = [
    (104, 0.07, False),
    (111, 0.16, False),
    (123, 0.04, False),
    (217, 0.08, True),
    (214, 0.15, True),
    (225, 0.05, True),
]
KEEP = (12,)
BONUS = 0.06


def calibrate(parts, held, groups, reg, ad, x, y):
    """Use predictions on separate sequences to fit the confidence display."""
    config = dict(
        format=1,
        epoch=2,
        bonus=BONUS,
        references=8604,
        models=parts,
        reference_id_hash=REFERENCE_HASH,
    )
    ids = slice(TRAIN, TRAIN + CALIBRATION)
    p, r, matched, ix = held
    src = groups[ix]
    same = (src[:, :, None] == src[:, None]).float()
    g = tuple(v[ids] for v in reg)
    raw = at.distribution(g, (p, r, matched, ix, same), cp.build_models(config), BONUS)
    result = cp.adjust(raw)
    hits = pr.km(result[0][:, None], y[ids, None])[:, 0, 0] <= 200
    signal = pr.indicators(result, ad[ids], g, x[ids])
    config["coverage"] = fit_precision.logistic(signal, hits)
    return config, result


def refit(normal, stress, reg, y, groups):
    parts = []
    for seed, rate, policy in TRIALS:
        torch.manual_seed(seed)
        mixed = []
        for a, b in zip(normal[:5], stress, strict=True):
            replace = torch.rand(len(a[0])) < rate
            block = [v.clone() for v in a]
            for u, v in zip(block, b, strict=True):
                u[replace] = v[replace]
            mixed.append(block)
        batch, coords, km, cfg = fit_atlas.tensors(
            mixed, tuple(v[:TRAIN] for v in reg), groups, y[:TRAIN], TRAIN
        )
        target = groups[:TRAIN, None] == groups[torch.cat([v[3] for v in mixed])]

        def snapshot(net, cycle):
            if cycle in KEEP:
                parts.append(
                    dict(
                        seed=seed,
                        cycle=cycle,
                        cfg=cfg,
                        weights={k: v.tolist() for k, v in net.state_dict().items()},
                    )
                )

        with torch.enable_grad():
            train(batch, km, TRAIN, seed, 15, 48, snapshot, aux=target, policy_loss=policy)
        del batch, coords, km
    return parts


def compact(data, path):
    """Store exact signed byte deltas against the unchanged Atlas descriptors."""
    from scripts.demo_runtime import digest

    if digest(at.BANK) != at.settings()[0]["sha256"]:
        raise ValueError("Restore the original Atlas file.")
    data = dict(data)
    data["typical"] = cp.unpack(data)[-1].numpy()
    with np.load(at.BANK, allow_pickle=False) as old:
        if not np.array_equal(data["points"][: len(old["points"])], old["points"]):
            raise ValueError("Expected the Atlas references first.")
        for j in range(7):
            k = f"ref{j}"
            data[k] = data[k].copy()
            data[k][: len(old[k])] -= old[k]
    np.savez_compressed(path, **data)


def main():
    from ml.inference import engine
    from scripts import combine, fit_regional, step20
    from scripts.benchmark import save
    from scripts.demo_runtime import digest

    base, tuned, epoch = engine.models()
    if epoch != 2:
        raise ValueError("Verified epoch 2 location layers required.")
    archive, rows, allowed, groups, _ = partitions()
    dest = step20.DEST / "calibration"
    x = fit_regional.encode(archive, rows, base, dest / "views")
    x[FULL:, 1:] = x[FULL:, :1].clone()
    n = TRAIN + CALIBRATION
    normal, stress, reg, ad, y = blocks(base, tuned, rows[:n], allowed[:n], groups[:n], x[:n])
    parts = refit(normal, stress, reg, y, groups)
    config, _ = calibrate(parts, normal[5], groups, reg, ad, x, y)
    folder = dest / combine.stamp(config)[:16]
    folder.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        compact(bank(tuned, rows, allowed, groups, x), folder / "compass.npz")
    config.update(sha256=digest(folder / "compass.npz"), atlas_sha256=digest(at.BANK))
    save(folder / "compass.json", config)
    print("Separate Compass calibration saved to", folder)


if __name__ == "__main__":
    main()
