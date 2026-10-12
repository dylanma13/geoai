"""Compass. Compare four views in a reference-adapted metric, then rerank locations."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize

from ml.inference import atlas as at, precision as pr, regional

BANK = Path(__file__).with_suffix(".npz")
TABLE = BANK.with_suffix(".json")


def describe(model, x):
    # The mean of per-view heads differs from applying the head to a mean.
    v = model.classif[:-2](x.flatten(0, 1)).reshape(len(x), 4, -1)
    # Only anonymous descriptors are saved, never full logits or photos.
    main = at.describe(model, x)
    center = model.classif[-2:](main[0])
    scores = center.log_softmax(1)
    return (*main, v.mean(1), scores)


def pack(desc, coords, groups, single, cells):
    data = at.pack(desc[:-1], coords, groups)
    data["cell"] = cells.short().numpy()
    z = desc[-1]
    vals, ix = z.topk(16, 1)
    data["pred"] = ix.short().numpy()
    data["mass"] = vals.softmax(1).half().numpy()
    data["strength"] = (
        torch.stack([vals[:, 0], z[torch.arange(len(z)), cells], (z.exp() * z).sum(1)], 1)
        .half()
        .numpy()
    )
    data["single"] = single.numpy()
    return data


def whiten(rows, group):
    # Downweight variations that occur frequently within a reference group.
    # All parameters come from the gallery, with no statistics across queries.
    n, d = rows.shape
    counts = group.bincount().clamp_min(1).float()
    means = rows.new_zeros(len(counts), d).index_add_(0, group, rows) / counts[:, None]
    centered = rows - means[group]
    factor = torch.linalg.cholesky(centered.T @ centered + torch.eye(d) * (0.8 * n / 5369))
    transform = torch.linalg.solve_triangular(factor, torch.eye(d), upper=False).T.contiguous()
    return transform, normalize(rows @ transform).T.contiguous()


def discriminant(rows, group):
    # Maximize separation of reference groups relative to variation within them.
    n, d = rows.shape
    scale = rows.std(0).clamp_min(0.0001)
    z = rows / scale
    count = group.bincount().clamp_min(1).float()
    avg = z.new_zeros(len(count), d).index_add_(0, group, z) / count[:, None]
    within = z - avg[group]
    eye = torch.eye(d)
    L = torch.linalg.cholesky(within.T @ within + 0.15 * n * eye)
    T = torch.linalg.solve_triangular(L, eye, upper=False).T
    total = z @ T
    values, V = torch.linalg.eigh(total.T @ total)
    projection = ((T @ V) * (values - 1).clamp_min(0).sqrt()) / scale[:, None]
    return projection, normalize(rows @ projection).T.contiguous()


def unpack(data):
    gps, group, refs = at.unpack(data)
    single = torch.from_numpy(data["single"])
    refs.append(
        (
            torch.from_numpy(data["center7"]),
            normalize(torch.from_numpy(data["ref7"]).float()).T.contiguous(),
        )
    )
    layers = []
    for j, (center, rows) in enumerate(refs):
        if j in (3, 4, 5, 6):
            rows[:, single] = 0
        layers.append((center, rows, *whiten(rows.T, group)))
    counts = group.bincount().float()
    # How geographically informative is each group? A group may span continents.
    extent = torch.zeros(len(gps), 3)
    for g in torch.where(counts > 1)[0]:
        ix = torch.where(group == g)[0]
        d = pr.km(gps[ix][None], gps[ix][None])[0]
        extent[ix] = torch.stack(
            [(((-d / r).exp().sum(1) - 1) / (len(ix) - 1)) for r in (75, 400, 1500)], 1
        )
    discr = [discriminant(layers[j][1].T, group) for j in (0, 1, 2)]
    priors = tuple(
        torch.from_numpy(data[k]).to(t)
        for k, t in (
            ("cell", torch.long),
            ("pred", torch.long),
            ("mass", torch.float32),
            ("strength", torch.float32),
        )
    )
    typical = (
        torch.from_numpy(data["typical"])
        if "typical" in data
        else familiarity(group, layers, discr)
    )
    return gps, group, layers, counts, extent, single, priors, discr, typical


def familiarity(group, layers, discr):
    # A match to a generic-looking reference carries less evidence.
    vectors = [layers[0][1], layers[1][3], layers[4][3], discr[1][1]]
    typical = []
    for v in vectors:
        pieces = []
        for a in range(0, len(group), 384):
            similarity = v[:, a : a + 384].T @ v
            same = group[a : a + 384, None] == group
            near = similarity.masked_fill(same, -2).topk(12, 1).values
            pieces.append(torch.stack([near[:, 0], near.mean(1)], 1))
        typical.append(torch.cat(pieces))
    return torch.cat(typical, 1)


def similarities(desc, bank):
    raw, metric = [], []
    for v, (mu, basis, proj, white) in zip(desc[:-1], bank[2], strict=True):
        q = v - mu
        raw.append(normalize(q) @ basis)
        metric.append(normalize(q @ proj) @ white)
    lda = [
        normalize((desc[j] - bank[2][j][0]) @ proj) @ basis
        for j, (proj, basis) in enumerate(bank[7])
    ]
    return raw, metric, desc[-1], lda


def prepare(reg, ad, sims, bank, blocked=None):
    gps, group, layers, counts, extent, single, priors, _, typical = bank
    raw, w, z, lda = sims
    pin, pts, _, mass = reg
    style = 0.3 * w[1] + 0.25 * w[4] + 0.2 * w[3] + 0.15 * w[6] + 0.1 * w[5]
    head = 0.31 * raw[0] + 0.28 * raw[7] + 0.23 * w[0] + 0.18 * w[2]
    sim = torch.where(single, 0.75 * head + 0.19 * w[1], 0.60 * head + 0.40 * style)
    disc = 0.36 * lda[0] + 0.35 * lda[1] + 0.29 * lda[2]
    sim = 0.74 * sim + 0.26 * disc - 0.12 * typical[:, 1]
    if blocked is not None:
        sim = sim.masked_fill(blocked, -8)
    score, ix = sim.topk(48, 1)
    src = group[ix]
    same = (src[:, :, None] == src[:, None]).float()
    matched = gps[ix]
    take = lambda v: v.gather(1, ix)

    def group_stats(s):
        total = s.new_zeros(len(s), len(counts))
        total.scatter_add_(1, group.expand_as(s), s)
        return total.gather(1, src)

    def stats(s):
        return [s, s - s[:, :1], s - s.mean(1, keepdim=True)]

    p = stats(score) + stats(take(head)) + [take(s) for s in raw + w] + [take(style)]
    p.extend(take(v) for v in lda)
    p.extend(typical[ix].unbind(2))
    for j, u in enumerate((raw[0], w[1], w[4], lda[1])):
        p.append(take(u) - typical[ix, 2 * j + 1])
    size = counts[src]
    p += [size.log(), single[ix].float(), *extent[ix].unbind(2), same.sum(2).log()]
    for s in [sim, head, style, raw[0], w[4], w[3], w[7]]:
        top = take(s)
        best = (same * top[:, None]).amax(2)
        p += [best, top - best]
    for s in [sim, head, style, w[0], w[1], disc]:
        total = group_stats(s)
        p += [total / size.sqrt(), (total - take(s)) / (size - 1).clamp_min(1).sqrt()]
    for c in (20, 40):
        p.append(at.log(group_stats((sim * c).softmax(1))))
    # Account for generic-looking scenes. Compare the probability of the
    # reference location to the fixed classifier's own prediction on that photo.
    cell, pred, weights, strength = priors
    q = torch.arange(len(z))[:, None]
    peaks = z.amax(1, keepdim=True)
    votes = z[q, cell[ix]]
    ref_pred = z[q[:, :, None], pred[ix]]
    val = strength[ix]
    overlap = (weights[ix] * ref_pred.exp()).sum(2)
    p += [
        votes,
        votes - peaks,
        votes - val[:, :, 1],
        *val.unbind(2),
        ref_pred[:, :, 0],
        at.log(overlap),
        at.log(overlap) - peaks,
        (ref_pred * weights[ix]).sum(2),
        peaks.expand_as(votes),
    ]
    cross = pr.km(matched, pts)
    near = pr.km(torch.stack([pin, ad], 1), matched)
    d = regional.distances(pts)
    refd = regional.distances(matched)
    peak = mass.amax(1, keepdim=True)
    ar = pr.km(ad[:, None], pts)[:, 0]
    r = [
        at.log(mass).clamp_min(-15),
        mass,
        at.log(mass / peak).clamp_min(-10),
        ar.log1p(),
        (-ar / 300).exp(),
        pr.km(pin[:, None], pts)[:, 0].log1p(),
    ]
    p += [near[:, 0].log1p(), near[:, 1].log1p(), cross.amin(2).log1p()]
    for rad in (75, 400, 1500):
        a = (-cross / rad).exp()
        b = (-refd / rad).exp()
        c = (-d / rad).exp()
        p += [
            at.log(at.support(a, mass)).clamp_min(-10),
            at.support(a, mass),
            (same * b).sum(2).log1p(),
            at.log(at.support(b, (score * 32).softmax(1))),
        ]
        r += [
            at.support(c, mass),
            at.log(at.support(c, mass)).clamp_min(-10),
            at.log(at.support(a.transpose(1, 2), (score * 32).softmax(1)) + 0.01),
        ]
    return torch.stack(p, 2), torch.stack(r, 2), matched, ix, same


class Voter(nn.Module):
    """Estimate match likelihood separately from distance to the region hypothesis."""

    def __init__(self, cols=98, regional_cols=15, width=48):
        super().__init__()

        def network(n, k):
            return nn.Sequential(
                nn.Linear(n, width),
                nn.SiLU(),
                nn.Linear(width, width // 2),
                nn.SiLU(),
                nn.Linear(width // 2, k),
            )

        self.identify = network(cols - 15, 4)
        self.local = network(regional_cols + 13, 1)
        self.vote = network(cols + 13, 1)

    def forward(self, p, r, mass, kernel, same):
        n = r.shape[1]
        author, near, rank, priority = self.identify(p[:, :, :-15]).unbind(2)
        score = 0.5 * author + 0.45 * near + 0.35 * p[:, :, 0]
        group = at.support(same, score.softmax(1))
        weights = (score + rank).softmax(1)
        votes = (priority + at.log(group)).softmax(1)
        aff = kernel[:, :, n:]
        sg = []
        for power in (1, 5, 25):
            cur = aff.pow(power)
            support = at.support(cur, weights)
            sg.extend(
                [
                    support,
                    (support + 0.002).log() * 0.3,
                    (at.support(cur, votes) + 0.002).log() * 0.3,
                ]
            )
        for value in (
            author.amax(1, keepdim=True),
            near.amax(1, keepdim=True),
            (weights * group).sum(1, keepdim=True),
            mass.amax(1, keepdim=True),
        ):
            sg.append(value.expand(-1, kernel.shape[1]))
        side = torch.stack(sg, 2)
        regional = at.log(mass) + self.local(torch.cat([r, side[:, :n]], 2)).squeeze(2)
        refs = at.log(weights) - 1 + self.vote(torch.cat([p, side[:, n:]], 2)).squeeze(2)
        return torch.cat([regional, refs], 1).softmax(1), (author, near, score)


def restore(data):
    # The first 6,647 rows are common to Atlas. Store byte differences to
    # avoid distributing a second nearly identical copy of these vectors.
    with np.load(at.BANK, allow_pickle=False) as old:
        for j in range(7):
            name = f"ref{j}"
            data[name][: len(old[name])] += old[name]
    return unpack(data)


def build_models(cfg):
    nets = []
    for part in cfg["models"]:
        net = Voter()
        weights = {key: torch.tensor(v, dtype=torch.float32) for key, v in part["weights"].items()}
        net.load_state_dict(weights, strict=True)
        nets.append((part["cfg"], net.eval().requires_grad_(False)))
    if not nets:
        raise ValueError("Missing Compass parameters.")
    return nets


@lru_cache(maxsize=1)
def settings():
    cfg = json.loads(TABLE.read_text(encoding="utf-8"))
    if (
        cfg.get("format") != 1
        or cfg.get("epoch") != 2
        or hashlib.sha256(BANK.read_bytes()).hexdigest() != cfg["sha256"]
        or hashlib.sha256(at.BANK.read_bytes()).hexdigest() != cfg["atlas_sha256"]
    ):
        raise ValueError("Compass and Atlas need the matching Step 20 files.")
    with np.load(BANK, allow_pickle=False) as data:
        bank = restore(dict(data))
    if (
        len(bank[0]) != cfg["references"]
        or (bank[0].abs() > torch.tensor([90, 180])).any()
        or not bank[-1].isfinite().all()
    ):
        raise ValueError("Invalid Compass reference bank.")
    return cfg, bank, build_models(cfg)


def adjust(result):
    """Approximate the maximum expected GeoScore within the winning region."""
    pin, pts, utility, mass = result
    lat, lon = pts.double().deg2rad().unbind(2)
    vec = torch.stack([lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()], -1)
    # Six smoothed spherical Weiszfeld updates. Keep concentrated predictions
    # close to the original pin. The distance cutoff excludes remote modes.
    for _ in range(6):
        d = pr.km(pin[:, None], pts)[:, 0].double()
        w = mass.double() * (-d / 1492.7).exp() / (d.square() + 64).sqrt() * (d < 2500)
        delta = (w[:, :, None] * vec).sum(1)
        x, y, z = delta.unbind(1)
        target = torch.stack([torch.atan2(z, torch.hypot(x, y)), torch.atan2(y, x)], 1).rad2deg()
        pin = torch.where((delta.norm(dim=1) > 1e-12)[:, None], target, pin)
    return pin, pts, utility, mass


@torch.inference_mode()
def rank(model, x, reg, ad):
    if x.ndim != 3 or x.shape[1:] != (4, 1024) or not len(x) or not x.isfinite().all():
        raise ValueError("Compass needs four finite embeddings per photo.")
    cfg, bank, nets = settings()
    block = prepare(reg, ad, similarities(describe(model, x), bank), bank)
    result = adjust(at.distribution(reg, block, nets, cfg["bonus"]))
    return result, pr.confidence(pr.indicators(result, ad, reg, x), cfg["coverage"])
