"""Optional Test 00 experiment using the five local training shards, without re-encoding."""

from contextlib import closing
from pathlib import Path

import torch
from torch.nn.functional import normalize

from ml.inference import atlas, compass, precision
from ml.training import catalog, scale
from scripts import final_eval, refine
from scripts.demo_runtime import digest


def verified():
    state = final_eval.checkpoint()
    expected = state["config"]
    run, mode = expected["run"], expected["mode"]
    report = refine.load_report(run, mode)
    banned = scale.exclusions()
    train, _, config = refine.data(run, mode, report, banned)
    if config != expected or len(train) != 219349:
        raise ValueError("The feature cache differs from the verified Step 10 run.")
    # Match the exact row order used by refine.data. The caller also uses
    # step17.source00, which excludes the catalog by ID, sequence and digest.
    names, groups = {}, []
    with closing(catalog.connect(catalog.DB, readonly=True)) as db:
        db.execute("BEGIN")
        for shard in report["bank"]["archives"]:
            i = shard["archive"]
            rows, _ = refine.previous.catalog_rows(db, i, banned)
            if scale.identity(run, i, rows) != shard["identity"]:
                raise ValueError("Catalog changed during verification.")
            for row in rows:
                groups.append(names.setdefault(row[4], len(names)))
    if len(groups) != len(train):
        raise ValueError("Missing sequence information.")
    return train, torch.tensor(groups), config


def build(model, vectors, coords, sequences):
    """Build two cosine search matrices in RAM. Modify only the caller's temporary copy."""
    if len(vectors) < 2 or not len(vectors) == len(coords) == len(sequences):
        raise ValueError("Reference columns have different lengths.")
    head = model.classif[:-2]
    h = torch.cat([head(s) for s in vectors.split(512)])
    centers = (vectors.mean(0), h.mean(0))
    for x, mean in zip((vectors, h), centers, strict=True):
        x.sub_(mean)
        x.div_(x.norm(dim=1, keepdim=True).clamp_min(1e-7))
    return vectors.T, h.T, centers, coords, sequences


def top_distinct(sim, sequences, count=16):
    scores, idx = sim.topk(min(128, sim.shape[1]), dim=1)
    order = sequences[idx]
    unique = ~(order[:, :, None] == order[:, None, :]).tril(-1).any(2)
    keep, picked = scores.masked_fill(~unique, -torch.inf).topk(min(count, scores.size(1)), dim=1)
    return keep, idx.gather(1, picked)


def rerank(model, x, result, bank):
    """Limit influence to locally supported reference clusters from distinct sequences."""
    visual, head, (mv, mh), gps, sequences = bank
    h, v = precision.vectors(model, x)
    qv = 0.6 * normalize(x[:, 0] - mv) + 0.4 * normalize(v - mv)
    qh = 0.6 * normalize(model.classif[:-2](x[:, 0]) - mh) + 0.4 * normalize(h - mh)
    similarity = 0.33 * (qv @ visual) + 0.67 * (qh @ head)
    scores, ix = top_distinct(similarity, sequences)
    refs = gps[ix]
    near = precision.km(refs, refs)
    valid = scores.isfinite()
    w = (scores * 28).softmax(1)
    others = ((near < 130) & valid[:, None]).sum(2) - 1
    supported = valid & (others >= 2)
    # Require agreement with at least one plausible Meridian region as well.
    d = precision.km(refs, result[1])
    nearby = atlas.support((-d / 300).exp().float(), result[3].float())
    extra = w * supported * (nearby / 0.16).clamp(0, 1)
    strength = 0.21 * extra.sum(1, keepdim=True)
    mass = torch.cat([result[3] * (1 - strength), 0.21 * extra], 1)
    pts = torch.cat([result[1], refs.double()], 1)
    pin = compass.adjust(atlas.decide(pts, atlas.kernel(pts), mass))[0]
    return torch.where(strength > 0.01, pin, result[0])


@torch.inference_mode()
def prepare(tuned):
    train, groups, config = verified()
    print(f"Searching {len(train):,} local references in {groups.unique().numel():,} sequences.")
    return build(tuned, train.features, train.gps, groups), dict(
        feature_sha256=config["features"], source=digest(Path(__file__)), references=len(train)
    )
