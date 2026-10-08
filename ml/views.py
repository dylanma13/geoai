"""Pixel-only multi-view geolocation with fixed crop geometry."""

import torch

from ml.inference.osv5m import transform
from ml.retrieval import hypotheses, affinity

VERSION = "views-v1"
VIEWS = ("center", "start", "end")


def boxes(size):
    """Match the Step 7 center zoom. The two outer views follow the longer axis."""
    w, h = size
    if min(w, h) < 2:
        raise ValueError("Image too small to crop.")
    side = round(0.70 * min(size))
    x, y = round((w - side) / 2), round((h - side) / 2)
    center = (x, y, x + side, y + side)
    # On nearly square frames keep the two views distinct.
    side = min(min(size), round(0.85 * max(size)))
    dx, dy = w - side, h - side
    x, y = (0, round(dy / 2)) if w >= h else (round(dx / 2), 0)
    return (center, (x, y, x + side, y + side), (dx - x, dy - y, w - x, h - y))


def pixels(image, skip_center=False):
    return torch.stack(
        [transform(image.crop(box)) for box in boxes(image.size)[int(skip_center) :]]
    )


# Compare voting on the original shortlist against blending image features before classification.
VOTE_WEIGHT = 0.20
FUSION_WEIGHT = 0.50
METHODS = {
    "baseline": "Original top guess",
    "consensus": "Consensus",
    "center_zoom": "Center zoom",
    "edges": "Edge votes",
    "all_votes": "All crop votes",
    "fusion": "Feature blend",
}


def select(loc, utility):
    return loc[torch.arange(len(loc)), utility.argmax(1)]


def votes(candidates, locations, logits):
    return (affinity(candidates, locations) * logits.softmax(1)[:, None]).sum(-1)


@torch.inference_mode()
def predict(model, features, views):
    """The prediction path takes only image embeddings. GPS labels are used in scoring."""
    if (
        features.ndim != 2
        or not len(features)
        or views.shape != (len(features), 3, features.shape[1])
    ):
        raise ValueError("Expected one original and three matching views per image.")
    if not torch.isfinite(features).all() or not torch.isfinite(views).all():
        raise ValueError("Non-finite image features.")
    results = []
    for base, extra in zip(features.split(64), views.split(64), strict=True):
        loc, _, scores = hypotheses(model, base)
        original = votes(loc, loc, scores)
        evidence = []
        for crop in extra.unbind(1):
            points, _, logits = hypotheses(model, crop.contiguous())
            evidence.append(votes(loc, points, logits))

        def choose(v):
            return select(loc, (1 - VOTE_WEIGHT) * original + VOTE_WEIGHT * v)

        center, first, last = evidence
        fused = (1 - FUSION_WEIGHT) * base + FUSION_WEIGHT * extra.mean(1)
        possibilities, _, logits = hypotheses(model, fused)
        output = dict(
            baseline=loc[:, 0],
            consensus=select(loc, original),
            center_zoom=choose(center),
            edges=choose((first + last) / 2),
            all_votes=choose((center + first + last) / 3),
            fusion=select(possibilities, votes(possibilities, possibilities, logits)),
        )
        if not all(torch.isfinite(v).all() for v in output.values()):
            raise ValueError("Non-finite location.")
        results.append(output)
    return {name: torch.cat([b[name] for b in results]) for name in METHODS}
