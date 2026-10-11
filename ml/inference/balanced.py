"""Rank GeoAI's existing geographic cells from the same four image embeddings.

Order is native center, tighter center, leading edge, trailing edge.
No image ID, EXIF, label or other query enters this module.
"""
from dataclasses import dataclass
import math

import torch

from ml.training.finetune import decode
from ml.views import select, votes


@dataclass(frozen=True)
class Recipe:
    center_zoom: float = .05
    area: float = 1.1
    norm: float = .385
    individual: float = 0.
    confidence: float = 0.

    def __post_init__(self):
        if not (0 <= self.center_zoom <= .5 and 0 <= self.area <= 2 and
                0 <= self.norm <= 1 and 0 <= self.individual <= 1 and 0 <= self.confidence <= 1):
            raise ValueError("Invalid fusion settings.")


DEFAULT = Recipe()


def standardized(v):
    return ((v-v.mean()) / v.std(unbiased=False).clamp_min(1e-7)).clamp(-3., 3.)


def adjustment(model, recipe):
    # The checkpoint stores angular extents on each side of the cell center
    # in units of 90 and 180 degrees. This local area proxy is used in log space.
    ctr = model.cell_center
    degrees = ctr.new_tensor([90., 180.])
    spans = (model.cell_size_up + model.cell_size_down) * degrees
    area = spans.prod(1).abs() * (ctr[:, 0] * (math.pi/2)).cos().abs()
    bias = recipe.area * standardized(area.clamp_min(1e-5).log())
    if recipe.norm:
        length = model.classif[-1].weight.norm(dim=1)
        bias = bias - recipe.norm * standardized(length.clamp_min(1e-7).log())
    if not torch.isfinite(bias).all():
        raise ValueError("Invalid geocell correction.")
    return bias


def outputs(model, x, recipe, bias):
    if x.ndim != 3 or x.shape[1] != 4 or not len(x) or not torch.isfinite(x).all():
        raise ValueError("Expected four finite embeddings for each photo.")
    side = (.5 - recipe.center_zoom) / 2.
    weights = x.new_tensor([.5, recipe.center_zoom, side, side])[None, :]
    if recipe.individual or recipe.confidence:
        logits = model.classif(x.flatten(0, 1)).reshape(len(x), 4, -1)
        if recipe.confidence:
            logp = logits.log_softmax(-1)
            entropy = -(logp.exp() * logp).sum(-1)
            weights = (weights.log() - recipe.confidence * entropy).softmax(-1)
    mixed = (x * weights[:, :, None]).sum(1)
    values = model.classif(mixed)
    if recipe.individual:
        values = torch.lerp(values, (logits*weights[:, :, None]).sum(1), recipe.individual)
    return values+bias, model.reg(mixed).reshape(len(mixed), -1, 2)


@torch.inference_mode()
def rank(model, x, recipe=DEFAULT, bias=None):
    """Return the chosen GPS point, 32 candidates, utility and relative map weights."""
    if bias is None:
        bias = adjustment(model, recipe)
    logits, offsets = outputs(model, x, recipe, bias)
    if not torch.isfinite(logits).all() or not torch.isfinite(offsets).all():
        raise ValueError("Invalid prediction head output.")
    scores, ids = logits.topk(min(32, logits.shape[1]), dim=1)
    pair = offsets[torch.arange(len(x), device=x.device)[:, None], ids]
    points = decode(model, ids.flatten(), pair.reshape(-1, 2)).reshape(len(x), -1, 2)
    utility = votes(points, points, scores)
    if not torch.isfinite(utility).all():
        raise ValueError("Invalid geographic utility.")
    return select(points, utility), points, utility, scores.softmax(1)
