"""Reweight geographic hypotheses only when text provides a language clue."""

from contextlib import closing
from functools import lru_cache
import torch

from ml.retrieval import affinity, hypotheses
from ml.training.catalog import check_version, connect

BONUS = 0.9  # Fixed logit bonus for strong country-language compatibility.


@lru_cache(maxsize=1)
def country_mix():
    # Only non-validation metadata from the training release. No Test 04 labels.
    with closing(connect(readonly=True)) as db:
        check_version(db)
        counts = {}
        for cell, country, n in db.execute(
            "SELECT cell,country,count(*) FROM labels WHERE val=0 AND length(country)=2 "
            "GROUP BY cell,country"
        ):
            counts.setdefault(cell, {})[country.upper()] = n
    return counts


@lru_cache(maxsize=4096)
def compatibility(country, code):
    from babel.core import get_global

    languages = get_global("territory_languages").get(country, {})
    matches = [v for k, v in languages.items() if k.split("_")[0] == code]
    if not matches:
        return 0.0
    return max(
        max(
            0.75 if v.get("official_status") else 0.0,
            min(1.0, float(v.get("population_percent") or 0) / 70.0),
        )
        for v in matches
    )


def support(cell, code, mix):
    counts = mix.get(cell, {})
    if not counts:
        return 0.0
    return sum(n * compatibility(c, code) for c, n in counts.items()) / sum(counts.values())


def rerank(coords, ids, logits, codes, mix):
    if len(codes) != len(coords):
        raise ValueError("One language decision per photo is required.")
    near = affinity(coords, coords)

    def choose(scores):
        utility = (near * scores.softmax(1)[:, None]).sum(-1)
        return coords[torch.arange(len(coords)), utility.argmax(1)]

    original = choose(logits)
    bonus = torch.zeros_like(logits)
    for i, code in enumerate(codes):
        if code:
            # English is widespread on travel signs. Give it less influence.
            gain = 0.25 if code == "en" else BONUS
            bonus[i] = gain * torch.tensor([support(cell, code, mix) for cell in ids[i].tolist()])
    adjusted = choose(logits + bonus)
    if not torch.isfinite(adjusted).all() or not torch.isfinite(original).all():
        raise ValueError("Invalid prediction")
    return coords[:, 0], original, adjusted


@torch.inference_mode()
def predict(model, features, codes):
    mix = country_mix() if any(codes) else {}
    results = []
    for i, batch in enumerate(features.split(64)):
        results.append(rerank(*hypotheses(model, batch), codes[i * 64 : i * 64 + len(batch)], mix))
    return {
        key: torch.cat(values)
        for key, values in zip(("baseline", "consensus", "with_text"), zip(*results), strict=True)
    }
