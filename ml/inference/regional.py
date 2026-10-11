"""GeoAI Step 17. Compare the two existing pins and re-rank the top 96 cells.

Only four image embeddings, fixed calibration values and the two heads enter
the prediction. The GPS targets used by the calibration script stay outside
the inference package.
"""

from functools import lru_cache
import json
from pathlib import Path

import torch

from ml.inference import balanced
from ml.training.finetune import decode, haversine_km
from ml.views import select

TABLE = Path(__file__).with_name("regional.json")
CELLS = 11399
SHORTLIST = 96
TEMPERATURE = 0.85
SCALE = 1492.7
VIEWS = (0.50, 0.05, 0.225, 0.225)


@lru_cache(maxsize=1)
def calibration():
    doc = json.loads(TABLE.read_text(encoding="utf-8"))
    prior = torch.tensor(doc["prior"], dtype=torch.float32)
    weights = doc["dynamic"]
    if (
        doc.get("format") != 1
        or prior.shape != (CELLS,)
        or not prior.isfinite().all()
        or not torch.isfinite(torch.tensor(list(weights.values()))).all()
    ):
        raise ValueError("Invalid Step 17 calibration table.")
    return prior, weights


def distances(points):
    """All great-circle distances within each photo's shortlist."""
    lat, lon = points.float().deg2rad().unbind(-1)

    def half_angle(v):
        return ((v[:, :, None] - v[:, None, :]) * 0.5).sin().square()

    a = half_angle(lat) + lat.cos()[:, :, None] * lat.cos()[:, None, :] * half_angle(lon)
    return a.clamp_(0, 1).sqrt_().asin_().mul_(12742)


def geometry(model):
    center = model.cell_center
    span = (model.cell_size_up + model.cell_size_down) * center.new_tensor([90.0, 180.0])
    area = span.prod(1).abs() * (center[:, 0] * (torch.pi / 2)).cos().abs()
    length = model.classif[-1].weight.norm(dim=1)
    return tuple(balanced.standardized(v.clamp_min(1e-5).log()).float() for v in (area, length))


def image_features(raw, original, offsets, crops, entropy, area, norm, d):
    """Per-cell evidence. Each scale votes separately at three radii."""
    correction = 1.1 * area - 0.385 * norm
    adjusted = raw + correction
    relative = adjusted - adjusted[:, :1]
    weights = raw.new_tensor(VIEWS)[None]
    average = (crops * weights[:, :, None]).sum(1)
    residual = crops - average[:, None]
    spread = (residual.square() * weights[:, :, None]).sum(1).clamp_min(0).sqrt()
    confidence = (weights.log() - entropy * 0.25).softmax(1)
    per_view = (crops + correction[:, None]).softmax(2)
    support = relative.softmax(1)
    plain = raw.softmax(1)

    def safe_log(x):
        return x.clamp_min(1e-6).log()

    features = {
        "c": relative,
        "areaL": area * relative.clamp_min(-4),
        "normL": norm * relative.clamp_min(-4),
        "big": relative.clamp(-3, 0),
        "reg": offsets.tanh().square().sum(2),
        "tune": raw - original,
        "center": crops[:, 0] - raw,
        "zoom": crops[:, 1] - raw,
        "logdiff": average - raw,
        "std": spread,
        "normraw": norm * raw,
        "soft": (per_view * weights[:, :, None]).sum(1).clamp_min(1e-7).log(),
    }
    for radius in (100, 700, 3000):
        kernel = (-d / radius).exp()
        features[f"dist{radius}"] = safe_log(kernel.mean(2))
        if radius < 3000:
            features[f"sup{radius}"] = safe_log((kernel @ support.unsqueeze(2)).squeeze(2))
    for radius in (80, 400, 1600):
        kernel = (-d / radius).exp()
        regional = (per_view @ kernel).clamp_min(1e-6)
        features[f"local{radius}"] = (regional * weights[:, :, None]).sum(1).log()
        features[f"std{radius}"] = regional.log().std(1)
        if radius != 400:
            features[f"edge{radius}"] = regional.max(1).values.log()

        features[f"diff{radius}"] = (regional * (confidence - weights)[:, :, None]).sum(1)
        features[f"plain{radius}"] = safe_log((kernel @ plain.unsqueeze(2)).squeeze(2))
        # Remove the cell's own vote to measure support from its neighbors.
        kernel.diagonal(dim1=1, dim2=2).zero_()
        features[f"comp{radius}"] = safe_log((kernel @ support.unsqueeze(2)).squeeze(2))
    return features


def candidates(base, tuned, x):
    if tuned is None:
        raise ValueError("Regional requires the verified tuned heads.")
    if x.ndim != 3 or x.shape[1] != 4 or len(x) == 0 or not x.isfinite().all():
        raise ValueError("Expected four finite embeddings per photo.")
    blended = (x * x.new_tensor(VIEWS)[None, :, None]).sum(1)
    logits = tuned.classif(blended)
    ids = (
        (logits + balanced.adjustment(tuned, balanced.DEFAULT))
        .topk(min(SHORTLIST, logits.shape[1]), 1)
        .indices
    )
    raw = logits.gather(1, ids)
    original = base.classif(blended).gather(1, ids)
    offsets = tuned.reg(blended).reshape(len(x), -1, 2)[torch.arange(len(x))[:, None], ids]
    pins = decode(tuned, ids.flatten(), offsets.reshape(-1, 2)).reshape(len(x), -1, 2)
    views = tuned.classif(x.flatten(0, 1)).reshape(len(x), 4, -1)
    logp = views.log_softmax(2)
    entropy = -(logp.exp() * logp).sum(2)
    crops = views.gather(2, ids[:, None].expand(-1, 4, -1))
    area, norm = geometry(tuned)
    d = distances(pins)
    feat = image_features(raw, original, offsets, crops, entropy, area[ids], norm[ids], d)
    if not pins.isfinite().all() or not all(v.isfinite().all() for v in feat.values()):
        raise ValueError("Non-finite regional estimate.")
    return ids, pins, d, feat


def choose_model(balanced_pin, combined_pin, pins, mass):
    """Choose either existing pin by its expected 400 km proximity to the shortlist."""
    pair = torch.stack([balanced_pin, combined_pin], 1)
    a, b = torch.broadcast_tensors(pair[:, :, None], pins[:, None])
    km = haversine_km(a.reshape(-1, 2), b.reshape(-1, 2)).reshape(a.shape[:-1])
    support = ((-km / 400).exp() * mass[:, None]).sum(2)
    use_base = support[:, 0] > support[:, 1]
    return torch.where(use_base[:, None], balanced_pin, combined_pin), use_base


def resolve(ids, pins, d, features, table, refine=True, scales=True):
    prior, weights = table
    relative = features["c"]
    values = relative + prior[ids]
    for name, coef in weights.items():
        if not scales and name.startswith(
            ("center", "zoom", "logdiff", "std", "soft", "edge", "diff", "local")
        ):
            continue
        values = values + coef * features[name]
    mass = (values / TEMPERATURE).softmax(1)
    utility = ((-d / SCALE).exp() @ mass.unsqueeze(2)).squeeze(2)
    if refine:
        # Only move within 400 km of the winning region. Break local ties with
        # the original Balanced + Tuned distribution at a finer spatial scale.
        nearby = d[torch.arange(len(d)), utility.argmax(1)] <= 400
        fine = ((-d / 125).exp() @ relative.softmax(1).unsqueeze(2)).squeeze(2)
        utility = utility + 0.08 * nearby * fine
    if not utility.isfinite().all():
        raise ValueError("Invalid regional score.")
    return select(pins, utility), pins, utility, mass


@torch.inference_mode()
def rank(base, tuned, x, balanced_pin, combined_pin, table=None, diagnostics=False):
    if table is None:
        table = calibration()
    inputs = candidates(base, tuned, x)
    result = resolve(*inputs, table)
    decision, use_base = choose_model(balanced_pin, combined_pin, result[1], result[3])
    out = {"regional": result, "adaptive": decision, "use_base": use_base}
    if diagnostics:
        out["no_refine"] = resolve(*inputs, table, refine=False)[0]
        out["no_scale_votes"] = resolve(*inputs, table, scales=False)[0]
    return out
