"""Fit a small regularized correction using only out-of-fold Test 04 development predictions."""

import torch


def optimize(f, mass, points, target, stress=0.25, penalty=0.0006):
    """Minimize geographic energy, with a second pass excluding each contributor."""
    from ml.inference import regional, precision

    count = min(40, mass.shape[1])
    top = mass.topk(count, 1).indices
    q = torch.arange(len(top))[:, None]
    pins = points[q, top]
    kernel = (-regional.distances(pins) / regional.SCALE).exp()
    truth = (-precision.km(pins, target[:, None]).squeeze(2) / regional.SCALE).exp()
    f = f.transpose(1, 2)[q, top].transpose(1, 2).contiguous()
    log = mass[q, top].clamp_min(1e-12).log()[:, None]
    weights = f.new_tensor([1 - stress, stress])
    with torch.enable_grad():
        coef = torch.zeros(f.size(-1), requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [coef], max_iter=55, tolerance_change=1e-9, line_search_fn="strong_wolfe"
        )

        def closure():
            optimizer.zero_grad()
            p = (log + f @ coef).softmax(2)
            loss = (p * ((p @ kernel) - 2 * truth[:, None])).sum(2)
            score = (p * truth[:, None]).sum(2)
            loss = (
                (loss - 0.035 * score.clamp_min(1e-8).log()) @ weights
            ).mean() + penalty * coef.square().sum()
            loss.backward()
            return loss

        optimizer.step(closure)
    if not coef.isfinite().all():
        raise ValueError("Invalid correction coefficients.")
    return coef.detach()


def logistic(features, hits):
    """Logistic calibration of P(pin error <= 200 km)."""
    mean = features.mean(0)
    scale = features.std(0, unbiased=False).clamp_min(0.01)
    x = ((features - mean) / scale).clamp(-5, 5)
    with torch.enable_grad():
        coef = torch.zeros(x.shape[1], requires_grad=True)
        bias = torch.zeros((), requires_grad=True)
        opt = torch.optim.LBFGS([coef, bias], max_iter=60, line_search_fn="strong_wolfe")

        def loss():
            opt.zero_grad()
            v = torch.nn.functional.binary_cross_entropy_with_logits(x @ coef + bias, hits.float())
            v = v + 0.001 * coef.square().sum()
            v.backward()
            return v

        opt.step(loss)
    return dict(
        mean=mean.tolist(),
        scale=scale.tolist(),
        coef=coef.tolist(),
        bias=bias.item(),
        base_rate=hits.float().mean().item(),
    )


def residual(features, mass, points, target, linear):
    """A shared 20-unit network. The two conditions get weights .6 and .4."""
    from ml.inference import precision, regional
    from torch import nn

    sel = mass.topk(32, 1).indices
    row = torch.arange(len(points))[:, None]
    f = features.transpose(1, 2)[row, sel].transpose(1, 2).contiguous()
    logp = mass[row, sel].clamp_min(1e-12).log()[:, None]
    pins = points[row, sel].float()
    kernel = (-regional.distances(pins) / regional.SCALE).exp()
    truth = (-precision.km(pins, target[:, None]).squeeze(2) / regional.SCALE).exp()
    torch.manual_seed(18)
    model = nn.Sequential(nn.Linear(f.size(-1), 20), nn.SiLU(), nn.Linear(20, 1, bias=False))
    opt = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.04)
    for _ in range(30):
        for i in torch.randperm(len(f)).split(256):
            opt.zero_grad()
            x = f[i]
            offsets = x @ linear + model(x).squeeze(3)
            p = (logp[i] + offsets).softmax(2)
            loss = (p * ((p @ kernel[i]) - 2 * truth[i, None])).sum(2)
            score = (p * truth[i, None]).sum(2)
            obj = ((loss - 0.035 * score.clamp_min(1e-8).log()) @ torch.tensor([0.6, 0.4])).mean()
            obj = obj + 0.00008 * sum(q.square().sum() for q in model.parameters())
            obj.backward()
            opt.step()
    return dict(
        linear=linear.tolist(),
        hidden=model[0].weight.tolist(),
        bias=model[0].bias.tolist(),
        out=model[2].weight.tolist(),
    )


def source():
    """Only the earlier Step 17 development and Step 15 audit supply targets."""
    import csv
    from ml.training import catalog, holdout
    from scripts import fit_regional, accuracy

    for name, spec in holdout.FILES.items():
        accuracy.checked(name, *spec)
    path = catalog.RAW / holdout.ARCHIVE
    rows, _ = holdout.select_rows(catalog.RAW / "test.csv", path, (set(), set(), set()))
    small, audit, _ = fit_regional.partitions(rows)
    dev = small + audit
    if accuracy.id_hash(dev) != "831904e9f9572166316df48504e1c3cd5bb4aee5869e142fe1c28cfe6b7976a6":
        raise ValueError("Unexpected development photos or order.")
    examples = {"4105150892883516", "721245032236530", "432511514521949", "830130287589651"}
    ids = {str(r[0]) for r in dev} | examples
    with (catalog.RAW / "test.csv").open(encoding="utf-8-sig") as f:
        lookup = {
            r["id"]: (r["sequence"], r["creator_id"]) for r in csv.DictReader(f) if r["id"] in ids
        }
    contributors = sorted(set(c for _, c in lookup.values()))
    author = torch.tensor([contributors.index(lookup[str(r[0])][1]) for r in dev])
    blocked = {lookup[k][0] for k in examples}
    return path, dev, author, blocked


def indices(rows, allowed, blocked):
    seen = set(blocked)
    keep = []
    for i, row in enumerate(rows):
        if allowed[i] and row[6] not in seen:
            keep.append(i)
            seen.add(row[6])
    return torch.tensor(keep)


@torch.no_grad()
def inputs(base, tuned, x, rows, author, blocked):
    from ml.inference import balanced, regional, precision
    from scripts import accuracy

    folds = torch.tensor([int(i >= 1280) + int(i >= 3328) for i in range(len(rows))])
    eligible = indices(rows, folds >= 0, blocked)
    if (
        accuracy.id_hash([rows[i] for i in eligible])
        != "2b84dd0135b897b77e6a3ee3224377b7b65ee0597f345316dfafd86570fd1428"
    ):
        raise ValueError("Unexpected reference population.")
    dev = []
    for z in x.split(64):
        ranks = [balanced.rank(model, z)[0] for model in (base, tuned)]
        dev.append(regional.rank(base, tuned, z, *ranks))
    reg = tuple(torch.cat([d["regional"][i] for d in dev]) for i in range(4))
    ad = torch.cat([d["adaptive"] for d in dev])
    desc = precision.vectors(tuned, x)
    # Only coarse cell centers enter the reference bank. No filenames or creator IDs.
    cells = torch.tensor([row[4] for row in rows])
    centers = (tuned.cell_center * torch.tensor([90.0, 180.0])).float()[cells]

    def bank(idx):
        return precision.pack([v[idx] for v in desc], centers[idx])

    batches = []
    for fold in range(3):
        idx = indices(rows, folds != fold, blocked)
        queries = torch.where(folds == fold)[0]
        if {rows[i][6] for i in idx} & {rows[i][6] for i in queries}:
            raise ValueError("Reference overlap between folds.")
        refs = precision.unpack(bank(idx))
        for q in queries.split(64):

            def features(exclude):
                return precision.evidence(
                    tuple(v[q] for v in reg), ad[q], tuple(v[q] for v in desc), refs, exclude
                )

            batches.append(
                torch.stack([features(None), features(author[q, None] == author[idx][None])], 1)
            )
    return reg, ad, torch.cat(batches), bank(eligible)


def main():
    import numpy as np
    from ml.inference import engine, precision
    from ml.training.finetune import haversine_km
    from scripts import fit_regional, step18, combine
    from scripts.demo_runtime import digest
    from scripts.benchmark import save

    base, tuned, epoch = engine.models()
    if epoch != 2:
        raise ValueError("Verified epoch 2 layers required.")
    archive, rows, author, blocked = source()
    dest = step18.DEST / "calibration"
    x = fit_regional.encode(archive, rows, base, dest)
    reg, ad, f, bank = inputs(base, tuned, x, rows, author, blocked)
    truth = torch.tensor([row[2:4] for row in rows], dtype=torch.float64)
    linear = optimize(f, reg[3], reg[1], truth, stress=0.5)
    cfg = residual(f, reg[3], reg[1], truth, linear)
    folder = dest / combine.stamp(cfg)[:16]
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "references.npz", **bank)
    cfg.update(
        format=1, extra_weight=0.18, reference_sha256=digest(folder / "references.npz"), coverage={}
    )
    delta = precision.correction(f[:, 0], cfg)
    ens = precision.refine(precision.route(reg, delta.unsqueeze(2), torch.ones(1)))
    for name, result in dict(regional=reg, refined=precision.refine(reg), ensemble=ens).items():
        hits = haversine_km(result[0], truth) <= 200
        cfg["coverage"][name] = logistic(precision.indicators(result, ad, reg, x), hits)
    save(folder / "precision.json", cfg)
    print("Saved a separate calibration under", folder)


if __name__ == "__main__":
    main()
