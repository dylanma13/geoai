"""Step 18. Image-only inference. Distances are great-circle kilometers."""

from functools import lru_cache
from pathlib import Path
import json

import numpy as np
import torch
from torch.nn.functional import normalize

from ml.inference import balanced, regional
from ml.views import select

BANK = Path(__file__).with_name("references.npz")
TABLE = Path(__file__).with_name("precision.json")


def km(a, b):
    """Pairwise distances per photo, without mixing examples in a batch."""
    lat, lon = a.double().deg2rad().unbind(-1)
    y, x = b.double().deg2rad().unbind(-1)
    h = ((lat[:, :, None] - y[:, None]) / 2).sin().square()
    h += (
        lat.cos()[:, :, None]
        * y.cos()[:, None]
        * ((lon[:, :, None] - x[:, None]) / 2).sin().square()
    )
    return h.clamp_(0, 1).sqrt_().asin_().mul_(12742).float()


def nearby(anchor, points, mass):
    """Move on the sphere. Preserve concentrated predictions and reject distant modes."""
    d = km(anchor[:, None], points)[:, 0]
    tight = (mass * (-d / 65).exp()).sum(1, keepdim=True)
    weight = mass.double() * (-0.5 * (d / 240).square()).exp() * (d <= 475)
    lat, lon = points.double().deg2rad().unbind(-1)
    unit = torch.stack([lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()], 2)
    shift = (weight[:, :, None] * unit).sum(1) / weight.sum(1, keepdim=True).clamp_min(1e-12)
    shift = normalize(shift)
    la, lo = anchor.double().deg2rad().unbind(-1)
    center = torch.stack([la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()], 1)
    displacement = (shift - center).norm(dim=1, keepdim=True) * 6371
    amount = ((0.55 - tight) / 0.42).clamp(0, 1).double()
    amount = torch.minimum(amount, 95 / displacement.clamp_min(1e-8))
    x, y, z = torch.lerp(center, shift, amount * 0.25).unbind(1)
    result = torch.stack([torch.atan2(z, torch.hypot(x, y)), torch.atan2(y, x)], 1).rad2deg()
    return torch.where((amount > 0) & (weight.sum(1, keepdim=True) > 1e-8), result, anchor.double())


def vectors(model, x):
    mixed = (x * x.new_tensor(regional.VIEWS)[None, :, None]).sum(1)
    return model.classif[:-2](mixed).float(), mixed.float()


def pack(descriptors, centers):
    """Store unit directions with symmetric per-row int8 quantization."""
    data = {"coordinates": centers.float().numpy()}
    for name, h in zip(("head", "visual"), descriptors, strict=True):
        mean = h.mean(0)
        v = h - mean
        data[name + "_mean"] = mean.numpy()
        data[name] = (
            (127 * v / v.abs().amax(1, keepdim=True).clamp_min(1e-8)).round().to(torch.int8).numpy()
        )
    return data


def unpack(data):
    centers = torch.from_numpy(data["coordinates"]).float()
    result = []
    if (
        centers.ndim != 2
        or centers.shape[1] != 2
        or len(centers) < 64
        or not centers.isfinite().all()
        or (centers.abs() > torch.tensor([90, 180])).any()
    ):
        raise ValueError("Invalid reference coordinates.")
    for name, n in (("head", 512), ("visual", 1024)):
        mean = torch.from_numpy(data[name + "_mean"]).float()
        rows = torch.from_numpy(data[name])
        if (
            rows.dtype != torch.int8
            or rows.shape != (len(centers), n)
            or mean.shape != (n,)
            or not mean.isfinite().all()
        ):
            raise ValueError("Invalid reference vectors.")
        result.append((mean, normalize(rows.float()).T.contiguous()))
    return centers, result


def evidence(reg, adaptive, desc, bank, exclude=None):
    """Compare agreement among crops, two heads and visually similar reference cells."""
    pin, points, _, mass = reg
    centers, vectors_by_layer = bank
    sims = [
        normalize(v - mu) @ reference
        for v, (mu, reference) in zip(desc, vectors_by_layer, strict=True)
    ]
    sim = 0.72 * sims[0] + 0.28 * sims[1]
    if exclude is not None:
        sim.masked_fill_(exclude, -5)
    values, idx = sim.topk(64, 1)
    visual = sims[1].gather(1, idx)
    dv = km(points, centers[idx])
    dr, da = km(torch.stack([pin, adaptive], 1), points).unbind(1)
    raw = mass.clamp_min(1e-12).log()
    delta = (raw - raw.amax(1, keepdim=True)).clamp_min(-6)
    consensus = (-da / 350).exp()
    support = (-dr / 350).exp()
    tight = (support * mass).sum(1, keepdim=True)
    f = dict(
        sharp=delta,
        adaptive=consensus,
        regional=support,
        uncertain=(consensus - support) * tight,
        local=(-da / 75).exp(),
    )

    def vote(d, w):
        return (d @ w.unsqueeze(2)).squeeze(2)

    for width in (100, 450, 1500):
        kernel = (-dv / width).exp()
        for k in (12, 28, 55):
            weight = (values * k).softmax(1)
            log = (vote(kernel, weight) + 0.025).log()
            f[f"v{width}_{k}"] = log
            if k == 28:
                f[f"v{width}_conf"] = log * tight
                f[f"v{width}_sim"] = log * (values[:, :1] - 0.5) * 4
                f[f"v{width}_gap"] = log * (values[:, :1] - values[:, 9:10]) * 4
                f[f"v{width}_visual"] = (vote(kernel, (visual * 30).softmax(1)) + 0.025).log()
                f[f"v{width}_peak"] = (kernel * (values[:, None] - 0.42).relu()).amax(2) * 4
    return torch.stack(list(f.values()), 2)


def route(reg, features, coef):
    """Fuse only candidates proposed by the query, so remote matches cannot add pins."""
    pin, points, utility, mass = reg
    d = regional.distances(points)
    kernel = (-d / regional.SCALE).exp()
    offset = (features @ coef).clamp(-12, 12)
    updated = (mass.clamp_min(1e-12).log() + offset).softmax(1)
    u = utility + (kernel @ (updated - mass).unsqueeze(2)).squeeze(2)
    return select(points, u), points, u, updated


def refine(result):
    pin, points, utility, mass = result
    return nearby(pin, points, mass), points, utility, mass


def indicators(result, adaptive, reg, x):
    """Predictors of 200 km coverage. No ground truth or file information."""
    pin, points, _, mass = result
    d = km(pin[:, None], points)[:, 0]
    gap = km(pin[:, None], torch.stack([adaptive, reg[0]], 1))[:, 0]
    edge = torch.nn.functional.cosine_similarity(x[:, 2], x[:, 3])
    signals = [
        mass.amax(1),
        (mass * mass.clamp_min(1e-12).log()).sum(1),
        (d * mass).sum(1).log1p(),
        edge,
        torch.nn.functional.cosine_similarity(x[:, 0], x[:, 1]),
        gap[:, 0].log1p(),
        gap[:, 1].log1p(),
    ]
    for scale in (40, 200, 1500):
        signals.append((mass * (-d / scale).exp()).sum(1))
    return torch.stack(signals, 1)


def confidence(features, spec):
    mean, scale, coef = [features.new_tensor(spec[k]) for k in ("mean", "scale", "coef")]
    result = (((features - mean) / scale).clamp(-5, 5) @ coef + spec["bias"]).sigmoid()
    if not result.isfinite().all():
        raise ValueError("Invalid confidence prediction.")
    return result


def correction(f, config):
    """Small residual network on top of a linear score adjustment."""
    w, hidden, bias, out = (f.new_tensor(config[k]) for k in ("linear", "hidden", "bias", "out"))
    y = torch.nn.functional.silu(torch.nn.functional.linear(f, hidden, bias))
    return f @ w + (y @ out.T).squeeze(2)


@lru_cache(maxsize=1)
def settings():
    from hashlib import sha256

    cfg = json.loads(TABLE.read_text(encoding="utf-8"))
    if cfg["format"] != 1 or sha256(BANK.read_bytes()).hexdigest() != cfg["reference_sha256"]:
        raise ValueError("Check the Step 18 calibration and reference file.")
    with np.load(BANK, allow_pickle=False) as data:
        refs = unpack(data)
    return cfg, refs


def combine(reg, adaptive, desc, config, bank):
    f = evidence(reg, adaptive, desc, bank)
    delta = correction(f, config)
    if not delta.isfinite().all():
        raise ValueError("Invalid ensemble output.")
    return refine(route(reg, delta.unsqueeze(2), delta.new_ones(1)))


@torch.inference_mode()
def rank(base, tuned, x, b, t, extra=None):
    initial = regional.rank(base, tuned, x, b, t)
    reg, ad = initial["regional"], initial["adaptive"]
    cfg, bank = settings()
    ensemble = combine(reg, ad, vectors(tuned, x), cfg, bank)
    choices = dict(regional=reg, refined=refine(reg), ensemble=ensemble)
    probabilities = {
        k: confidence(indicators(v, ad, reg, x), cfg["coverage"][k]) for k, v in choices.items()
    }
    if extra is not None:
        if extra.shape != x[:, 0].shape or not extra.isfinite().all():
            raise ValueError("Invalid fifth view.")
        # The original four-view result stays available for comparison.
        wide = torch.lerp(x, extra[:, None], cfg["extra_weight"])
        pair = [balanced.rank(m, wide)[0] for m in (base, tuned)]
        high = regional.rank(base, tuned, wide, *pair)
        choices["detail"] = combine(
            high["regional"], high["adaptive"], vectors(tuned, wide), cfg, bank
        )
    return initial, choices, probabilities
