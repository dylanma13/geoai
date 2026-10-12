"""One image encoder shared by the GeoAI prediction modes."""

from functools import lru_cache

import torch

from ml.inference import balanced, regional, precision, detail, atlas, compass, meridian
from ml.inference.locations import candidate, distance
from ml.inference.osv5m import get_model, transform
from ml.retrieval import hypotheses
from ml.training import refine
from ml.training.features import CACHE_VERSION, ROOT
from ml.training.finetune import Heads
from ml.views import boxes, FUSION_WEIGHT, pixels, select, votes

DEFAULT_MODE = "compass"
EXPORT = ROOT / "artifacts" / "step11" / "verified.pt"


def tuned_model(base, state):
    config = state["config"]
    if config["encoder"] != CACHE_VERSION or config["recipe"] != refine.RECIPE:
        raise ValueError("Incompatible encoder or training settings.")
    heads = Heads(base).eval()
    heads.restore(state["weights"])
    return refine.predictor(base, heads)


def rank(model, features):
    loc, _, logits = hypotheses(model, features)
    utility = votes(loc, loc, logits)
    if not torch.isfinite(utility).all() or not torch.isfinite(loc).all():
        raise ValueError("Invalid geographic prediction.")
    return select(loc, utility), loc, utility, logits.softmax(1)


def explain(model, features):
    return describe(*rank(model, features))


def describe(primary, loc, utility, support):
    choices = [primary[0].tolist()]
    for idx in utility[0].argsort(descending=True, stable=True).tolist():
        point = loc[0, idx].tolist()
        if all(distance(*point, *other) >= 100 for other in choices):
            choices.append(point)
        if len(choices) == 3:
            break
    return {
        "places": [candidate(*point) for point in choices],
        "heat": [
            [*point, weight]
            for point, weight in zip(loc[0].tolist(), support[0].tolist(), strict=True)
        ],
    }


@lru_cache(maxsize=1)
def models():
    base = get_model()
    if not EXPORT.exists():
        return base, None, None
    state = torch.load(EXPORT, map_location="cpu", weights_only=True)
    if state.get("format") != 1 or not state.get("verified_rows"):
        raise ValueError("Run Step 11 verification again.")
    return base, tuned_model(base, state), state["epoch"]


def has_reference_models():
    return all(
        model.BANK.is_file() and model.TABLE.is_file()
        for model in (precision, atlas, compass, meridian)
    )


@torch.inference_mode()
def locate(image, high_resolution=False):
    base, tuned, epoch = models()
    x = base.encode(torch.cat([transform(image)[None], pixels(image)]))
    fused = (1 - FUSION_WEIGHT) * x[:1] + FUSION_WEIGHT * x[1:].mean(0, keepdim=True)
    results = {"original": explain(base, fused), "epoch": epoch, "default": "balanced"}
    base_rank = balanced.rank(base, x[None])
    results["balanced"] = describe(*base_rank)
    ref, new = [results[k]["places"][0] for k in ("original", "balanced")]
    results["balanced_shift_km"] = round(
        distance(ref["latitude"], ref["longitude"], new["latitude"], new["longitude"]), 3
    )
    # Show each crop independently so the explorer can display disagreement.
    view_model = tuned if tuned is not None else base
    pins = rank(view_model, x)[0].tolist()
    w, h = image.size
    side = min(w, h)
    left, top = round((w - side) / 2), round((h - side) / 2)
    rects = [(left, top, left + side, top + side), *boxes((w, h))]
    results["views"] = [
        dict(point=candidate(*pair), box=[left / w, top / h, right / w, bottom / h])
        for pair, (left, top, right, bottom) in zip(pins, rects, strict=True)
    ]
    if tuned is not None:
        results["tuned"] = explain(tuned, fused)
        tuned_rank = balanced.rank(tuned, x[None])
        results["combined"] = describe(*tuned_rank)
        if epoch == 2 and len(base.cell_center) == regional.CELLS and has_reference_models():
            extra = (
                detail.detail_encode(base, detail.detail_tensor(image)[None])
                if high_resolution
                else None
            )
            scored, choices, confidence = precision.rank(
                base, tuned, x[None], base_rank[0], tuned_rank[0], extra
            )
            results["default"] = DEFAULT_MODE
            for name, voter in (("atlas", atlas), ("compass", compass), ("meridian", meridian)):
                choices[name], confidence[name] = voter.rank(
                    tuned, x[None], scored["regional"], scored["adaptive"]
                )
            if high_resolution:
                choices["deep"] = meridian.scan(
                    base, tuned, image, x[None], scored, extra, choices["meridian"]
                )
            chosen = "balanced" if scored["use_base"].item() else "combined"
            results["adaptive_source"] = chosen
            results["adaptive"] = results[chosen]
            for name, estimate in choices.items():
                results[name] = describe(*estimate)
                if name in confidence:
                    results[name]["p200"] = float(confidence[name][0])
        point = results["combined"]["places"][0]
        results["combined_shift_km"] = round(
            distance(new["latitude"], new["longitude"], point["latitude"], point["longitude"]), 3
        )
        a, b = [results[k]["places"][0] for k in ("original", "tuned")]
        results["shift_km"] = round(
            distance(a["latitude"], a["longitude"], b["latitude"], b["longitude"]), 3
        )
    return results
