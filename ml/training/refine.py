"""GeoAI Step 10. Fit a small copy of the geographic heads from cached single views."""

import math
import time
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from ml.retrieval import PARAMETERS, hypotheses
from ml.views import select, votes
from .finetune import Heads, haversine_km, normalized_target

RECIPE = dict(
    version=1,
    epochs=3,
    batch=128,
    rate=1e-5,
    weight_decay=0.01,
    geo_weight=0.25,
    seed=2010,
    save_every=250,
)


def predictor(base, heads):
    return SimpleNamespace(
        classif=heads.classif,
        reg=heads.reg,
        cell_center=base.cell_center,
        cell_size_up=base.cell_size_up,
        cell_size_down=base.cell_size_down,
    )


@torch.inference_mode()
def predict(model, features):
    """Consensus over the same geographic shortlist used in Step 8."""
    results = []
    for part in features.split(64):
        loc, _, logits = hypotheses(model, part)
        results.append(select(loc, votes(loc, loc, logits)))
    result = torch.cat(results)
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite prediction.")
    return result


def offsets(head, x, ids):
    # The frozen final layer emits 22,798 numbers. Only two per requested cell are needed.
    for layer in list(head.children())[:-1]:
        x = layer(x)
    last = head[-1]
    w = last.weight.view(-1, 2, x.shape[1])[ids]
    b = last.bias.view(-1, 2)[ids]
    return torch.bmm(w, x.unsqueeze(-1)).squeeze(-1) + b


def objective(base, heads, x, cell, gps, geo_weight):
    logits = heads.classif(x)
    raw = offsets(heads.reg, x, cell)
    target = normalized_target(base, cell, gps)
    ce = F.cross_entropy(logits, cell)
    reg = F.smooth_l1_loss(1.2 * raw.tanh(), target, beta=0.1)
    # An auxiliary ranking cost favors plausible nearby cells over remote errors.
    # Distances to fixed cell centers are targets. Only the probabilities take gradients.
    values, ids = logits.topk(min(PARAMETERS["cells"], logits.shape[1]), dim=1)
    with torch.no_grad():
        centers = base.cell_center[ids] * logits.new_tensor([90.0, 180.0])
        truth = gps[:, None, :].expand_as(centers)
        km = haversine_km(centers.reshape(-1, 2), truth.reshape(-1, 2)).reshape_as(values)
        cost = (1 - torch.exp(-km / PARAMETERS["geo_scale_km"])).float()
    geographic = (values.softmax(1) * cost).sum(1).mean()
    loss = ce + reg + geo_weight * geographic
    if not torch.isfinite(loss):
        raise ValueError("Training loss is not finite.")
    return loss


def update(base, heads, data, idx, optimizer, recipe):
    optimizer.zero_grad(set_to_none=True)
    loss = objective(
        base, heads, data.features[idx], data.cells[idx], data.gps[idx], recipe["geo_weight"]
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(heads.trainable().values(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach().item()


def smoke(base, train):
    """Exercise one disposable update and verify that both heads receive gradients."""
    heads = Heads(base)
    init = heads.snapshot()
    opt = torch.optim.AdamW(heads.trainable().values(), lr=RECIPE["rate"])
    ids = torch.linspace(0, len(train) - 1, min(len(train), RECIPE["batch"])).long()
    loss = update(base, heads, train, ids, opt, RECIPE)
    for name in ("classif.4.weight", "reg.4.weight"):
        p = heads.trainable()[name]
        if p.grad is None or not torch.count_nonzero(p.grad) or torch.equal(p, init[name]):
            raise ValueError(f"No gradient or update for {name}")
    return loss


def fit(base, train, val, config, folder, metric, save):
    """Resume from the last committed batch. Validation alone chooses the candidate."""
    recipe = config["recipe"]
    heads = Heads(base)
    opt = torch.optim.AdamW(
        heads.trainable().values(), lr=recipe["rate"], weight_decay=recipe["weight_decay"]
    )
    steps = math.ceil(len(train) / recipe["batch"])
    last = folder / "resume.pt"

    def assess():
        heads.eval()
        return metric(haversine_km(predict(predictor(base, heads), val.features), val.gps).numpy())

    if last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError(
                "Inputs or settings changed. Preserve the previous Step 10 folder before restarting."
            )
        heads.restore(state["head"])
        opt.load_state_dict(state["optimizer"])
        print(
            f"Resuming | completed epochs {len(state['history'])} | batches in current epoch {state['step']}",
            flush=True,
        )
    else:
        state = dict(
            config=config, baseline=assess(), history=[], step=0, total=0.0, best=None, best_epoch=0
        )

    def commit():
        state["head"] = heads.snapshot()
        state["optimizer"] = opt.state_dict()
        save(last, state)

    print(f"Original validation GeoScore {state['baseline']['geoscore']:.2f}", flush=True)
    for epoch in range(len(state["history"]) + 1, recipe["epochs"] + 1):
        heads.train()
        rng = torch.Generator().manual_seed(recipe["seed"] + epoch)
        order = torch.randperm(len(train), generator=rng)
        start, skipped = time.monotonic(), state["step"]
        for j, idx in enumerate(order.split(recipe["batch"])):
            if j < skipped:
                continue
            progress = ((epoch - 1) * steps + j) / (steps * recipe["epochs"])
            opt.param_groups[0]["lr"] = recipe["rate"] * (
                0.55 + 0.45 * math.cos(math.pi * progress)
            )
            state["total"] += update(base, heads, train, idx, opt, recipe) * len(idx)
            state["step"] = j + 1
            if (j + 1) % recipe["save_every"] == 0:
                commit()
            if j == skipped or (j + 1) % 100 == 0 or j + 1 == steps:
                left = (steps - j - 1) * (time.monotonic() - start) / (j + 1 - skipped)
                print(
                    f"Epoch {epoch} | update {j + 1:,}/{steps:,} | ~{left / 60:.1f} min left in epoch",
                    flush=True,
                )
        score = assess()
        if (
            state["best"] is None
            or score["geoscore"] > state["history"][state["best_epoch"] - 1]["metrics"]["geoscore"]
        ):
            state["best"] = heads.snapshot()
            state["best_epoch"] = epoch
        state["history"].append(dict(epoch=epoch, loss=state["total"] / len(train), metrics=score))
        print(
            f"Epoch {epoch} | validation GeoScore {score['geoscore']:.2f} | median {score['median_km']:.2f} km",
            flush=True,
        )
        state.update(step=0, total=0.0)
        commit()
    best = state["history"][state["best_epoch"] - 1]["metrics"]
    heads.restore(state["best"])
    candidate = dict(
        config=config, epoch=state["best_epoch"], weights=state["best"], validation=best
    )
    save(folder / "candidate.pt", candidate)
    print(
        f"Best tuned epoch {candidate['epoch']} | validation change "
        f"{best['geoscore'] - state['baseline']['geoscore']:+.2f}. Keeping the original as default."
    )
    return predictor(base, heads), dict(
        original=state["baseline"], epochs=state["history"], chosen=candidate["epoch"]
    )
