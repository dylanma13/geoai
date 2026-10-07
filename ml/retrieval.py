"""Exact cosine search on training photos and geographic reranking of OSV-5M predictions."""

from dataclasses import dataclass
import torch

from ml.training.finetune import decode, haversine_km

PARAMETERS = dict(
    shortlist=64,
    neighbors=12,
    cells=32,
    temperature=0.05,
    geo_scale_km=1492.7,
    retrieval_weight=0.20,
)
METHODS = ("baseline", "nearest", "consensus", "hybrid")


def normalized(x):
    norm = x.norm(dim=1, keepdim=True)
    if not torch.isfinite(norm).all() or (norm < 1e-8).any():
        raise ValueError("Invalid or zero-length embedding")
    return x / norm


def fit(x):
    if x.ndim != 2 or len(x) < 2:
        raise ValueError("Need at least two reference photos")
    center = x.mean(0)
    return center, normalized(x - center)


@dataclass
class Matches:
    index: torch.Tensor
    similarity: torch.Tensor
    weights: torch.Tensor


def search(matrix, center, sequences, queries):
    """Search the complete index per query batch. Allow one vote per camera sequence."""
    sim = normalized(queries - center) @ matrix.T
    values, idx = sim.topk(min(len(matrix), PARAMETERS["shortlist"]), dim=1)
    groups = sequences[idx]
    duplicate = (groups[:, :, None] == groups[:, None, :]).tril(-1).any(2)
    top, order = values.masked_fill(duplicate, -torch.inf).topk(
        min(values.shape[1], PARAMETERS["neighbors"]), dim=1
    )
    return Matches(idx.gather(1, order), top, (top / PARAMETERS["temperature"]).softmax(1))


def affinity(a, b):
    """Great-circle utility for two sets of positions, including across the date line."""
    u, v = torch.broadcast_tensors(a[:, :, None, :], b[:, None, :, :])
    d = haversine_km(u.reshape(-1, 2), v.reshape(-1, 2)).view(u.shape[:-1])
    return torch.exp(-d / PARAMETERS["geo_scale_km"])


def combine(locations, probabilities, neighbors, weights):
    # Candidate locations stay on the model's geographic hypotheses.
    # Averages of latitude/longitude could put a prediction in the ocean.
    model_score = (affinity(locations, locations) * probabilities[:, None]).sum(-1)
    neighbor_score = (affinity(locations, neighbors) * weights[:, None]).sum(-1)
    weight = PARAMETERS["retrieval_weight"]
    joint = (1 - weight) * model_score + weight * neighbor_score
    rows = torch.arange(len(locations))
    return dict(
        baseline=locations[:, 0],
        nearest=neighbors[:, 0],
        consensus=locations[rows, model_score.argmax(1)],
        hybrid=locations[rows, joint.argmax(1)],
    )


@torch.inference_mode()
def hypotheses(model, queries):
    """Return the original model's top locations before any external evidence."""
    logits = model.classif(queries)
    offsets = model.reg(queries).reshape(len(queries), -1, 2)
    if not torch.isfinite(logits).all() or not torch.isfinite(offsets).all():
        raise ValueError("Non-finite output from the original prediction heads.")
    scores, ids = logits.topk(min(logits.shape[1], PARAMETERS["cells"]), dim=1)
    # Keep the exact Step 4.7 argmax behavior even in a tie.
    first = logits.argmax(1)
    pos = (ids == first[:, None]).long().argmax(1)
    rows = torch.arange(len(first))
    ids[rows, pos] = ids[:, 0].clone()
    ids[:, 0] = first
    raw = offsets[rows[:, None], ids]
    coords = decode(model, ids.flatten(), raw.reshape(-1, 2)).view(len(queries), -1, 2)
    return coords, ids, scores


@torch.inference_mode()
def predict(model, index, queries):
    """Only feature vectors enter from the query side. No query labels are needed."""
    matches = search(index["matrix"], index["center"], index["sequences"], queries)
    coords, _, scores = hypotheses(model, queries)
    pred = combine(coords, scores.softmax(1), index["gps"][matches.index], matches.weights)
    if not all(torch.isfinite(value).all() for value in pred.values()):
        raise ValueError("Non-finite predicted location")
    return pred, matches
