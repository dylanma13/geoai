"""Reproduce the Step 17 calibration separately from evaluation and live prediction.

This optional command writes a NEW table under artifacts/step17. CPU floating
point details can differ across machines. It never replaces the shipped table.
Only development rows supply targets. The pretrained encoder and both sets of
location heads stay frozen.
"""

import random

import torch
from torch.nn.functional import normalize

from ml.inference import balanced, engine, regional
from ml.training import catalog, holdout
from scripts import accuracy, combine, step17
from scripts.benchmark import save


def partitions(rows):
    """Exclude the complete pilot and earlier development sequences before the two audits."""
    pool = list(rows)
    random.Random(600).shuffle(pool)
    pilot = pool[:512]
    excluded = {r[6] for r in pilot}
    previous = [r for r in pool[512:] if r[6] not in excluded][:2048]

    def distinct(items):
        group = []
        for item in items:
            if item[6] not in excluded:
                excluded.add(item[6])
                group.append(item)
        return group

    dev = distinct(previous)
    remaining = distinct(pool[512:])
    random.Random(150031).shuffle(remaining)
    return pilot + dev[:768], remaining[:4096], remaining[4096:4864]


def source():
    for name, spec in holdout.FILES.items():
        accuracy.checked(name, *spec)
    archive = catalog.RAW / holdout.ARCHIVE
    samples, _ = holdout.select_rows(catalog.RAW / "test.csv", archive, (set(), set(), set()))
    calibration, old, fresh = partitions(samples)
    if (
        len(calibration) != 1280
        or accuracy.id_hash(old) != accuracy.AUDIT_IDS
        or accuracy.id_hash(fresh)
        != "ce6092bd1df15b52fd0b77b45551e8b5c9f309364fa9973ed075fc3ea9a371f2"
    ):
        raise ValueError("Test 04 membership changed.")
    return archive, calibration, fresh


@torch.no_grad()
def cell_features(model):
    """Precompute spatial crowding and similarity between cell classifiers."""
    standard = balanced.standardized
    area, norm = regional.geometry(model)
    W = model.classif[-1].weight
    U = normalize(W)
    ctr = model.cell_center * torch.tensor([90.0, 180.0])
    size = (model.cell_size_down + model.cell_size_up) * torch.tensor([90.0, 180.0])
    lat, lon = ctr.deg2rad().unbind(-1)
    shape = size[:, 0] / (size[:, 1] * lat.cos().abs()).clamp_min(0.0001)
    features = {
        "area": area,
        "norm": norm,
        "bias": standard(model.classif[-1].bias),
        "mass": standard(W @ W.mean(0)),
        "area2": area.square(),
        "norm+": norm.relu(),
        "shape": standard(shape.clamp_min(0.001).log().abs()),
        "lat": standard(ctr[:, 0].abs()),
    }
    xyz = torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), 1)
    blocks = []
    for chunk in xyz.split(384):
        d = torch.cdist(chunk, xyz) * 6371
        blocks.append(
            torch.stack(
                [
                    d.topk(17, largest=False).values[:, 16],
                    (-d / 100).exp().sum(1),
                    (-d / 500).exp().sum(1),
                ],
                1,
            )
        )
    for key, col in zip(("sixteen", "d100", "d500"), torch.cat(blocks).T):
        features[key] = standard(col.clamp_min(0.001).log())
    # Limit peak memory by processing a few hundred cells at a time.
    blocks = []
    xyz = xyz.float()
    for start in range(0, len(xyz), 256):
        d = torch.cdist(xyz[start : start + 256], xyz) * 6371
        sim = U[start : start + 256] @ U.T
        nearest = d.topk(65, largest=False).indices[:, 1:]
        close = sim.gather(1, nearest)
        best, ix = sim.topk(65)
        separation = d.gather(1, ix)[:, 1:]
        logd = (separation + 10).log()
        block = {
            "regional": close.mean(1),
            "n4": close[:, :4].mean(1),
            "n16": close[:, :16].mean(1),
            "nmax": close.max(1).values,
            "nstd": close.std(1),
            "simmean": best[:, 1:].mean(1),
            "simtop": best[:, 1:5].mean(1),
            "simstd": best[:, 1:].std(1),
            "logavg": logd.mean(1),
            "simrange": logd.std(1),
            "others": sim.std(1),
            "allavg": sim.mean(1),
        }
        for width in (80, 350, 1400):
            adj = (-d / width).exp()
            block[f"aff{width}"] = ((sim * adj).sum(1) - 1) / (adj.sum(1) - 1).clamp_min(0.05)
            if width != 80:
                block[f"diff{width}"] = sim.masked_fill(d < width, -2).topk(4).values.mean(1)
            block[f"fr{width}"] = (-separation / width).exp().mean(1)
        blocks.append(block)
    for name in blocks[0]:
        features[name] = standard(torch.cat([block[name] for block in blocks]))
    return {name: val.float() for name, val in features.items()}


def optimize(inputs, kernel, target):
    """Fit a small, regularized linear correction to the shortlist logits."""
    coeff = torch.zeros(inputs.shape[-1], requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [coeff],
        max_iter=65,
        tolerance_grad=1e-8,
        tolerance_change=1e-10,
        line_search_fn="strong_wolfe",
    )

    def loss():
        optimizer.zero_grad()
        p = (inputs[:, :, 0] + inputs @ coeff).softmax(1)
        self_support = torch.bmm(kernel, p.unsqueeze(2)).squeeze(2)
        energy = (p * (self_support - 2 * target)).sum(1)
        log_support = (p * target).sum(1).clamp_min(1e-9).log()
        objective = (energy - 0.045 * log_support).mean() + 0.001 * coeff.square().sum()
        objective.backward()
        return objective

    optimizer.step(loss)
    if not torch.isfinite(coeff).all():
        raise ValueError("Calibration diverged.")
    return coeff.detach()


def fit(base, tuned, x, gps):
    if len(x) != len(gps) or gps.shape != (len(x), 2):
        raise ValueError("Image and GPS counts must match.")
    cells = cell_features(base)
    if "diff80" in cells:
        raise ValueError("The short-range crop response must be image-dependent.")
    matrices, kernels, targets = [], [], []
    # Maintain feature order across runs. c is the logit before calibration.
    names = """c area norm bias mass d100 d500 sixteen area2 norm+ shape lat
        dist100 dist700 dist3000 areaL normL big reg tune center zoom logdiff std sup100 sup700
        local80 local400 local1600 std80 std400 std1600 edge80 edge1600 diff400 diff1600
        plain80 plain400 plain1600 comp80 comp400 comp1600 normraw soft regional n4 n16
        nmax nstd simmean simtop simstd logavg simrange others allavg aff80 diff80 fr80
        aff350 diff350 fr350 aff1400 diff1400 fr1400""".split()
    with torch.no_grad():
        for views, labels in zip(x.split(64), gps.split(64), strict=True):
            ids, pins, d, features = regional.candidates(base, tuned, views)
            if cells.keys() & features.keys() or set(names) != cells.keys() | features.keys():
                raise ValueError("Calibration features changed.")
            features.update({k: vec[ids] for k, vec in cells.items()})
            matrices.append(torch.stack([features[k] for k in names], 2))
            kernels.append((-d / regional.SCALE).exp())
            joined = torch.cat((pins, labels[:, None]), 1)
            target_km = regional.distances(joined)[:, :-1, -1]
            targets.append((-target_km / regional.SCALE).exp())
    coefficients = dict(
        zip(names, optimize(torch.cat(matrices), torch.cat(kernels), torch.cat(targets)).tolist())
    )
    prior = sum(vec * coefficients[k] for k, vec in cells.items())
    return dict(
        format=1,
        epoch=2,
        calibration_photos=len(x),
        prior=[round(v, 7) for v in prior.tolist()],
        dynamic={k: v for k, v in coefficients.items() if k not in cells},
    )


def encode(archive, rows, base, folder):
    key = combine.stamp(dict(combine.source_version(), sample=accuracy.id_hash(rows), device="cpu"))
    cache = folder / key[:16]
    cache.mkdir(parents=True, exist_ok=True)
    return combine.scan(cache, archive, rows, base, key)


def main():
    base, tuned, epoch = engine.models()
    if epoch != 2:
        raise ValueError("The Step 11 epoch 2 export is required.")
    archive, rows, _ = source()
    path = step17.DEST / "calibration"
    x = encode(archive, rows, base, path)
    print("Fitting the regional calibration on 1,280 development photos.")
    table = fit(base, tuned, x, torch.tensor([r[2:4] for r in rows], dtype=torch.float64))
    dest = path / ("regional-" + combine.stamp(table)[:16] + ".json")
    save(dest, table)
    print("Saved separate calibration to", dest)


if __name__ == "__main__":
    main()
