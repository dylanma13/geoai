"""CPU fine-tuning of the two pretrained geographic heads, using fixed CLIP features."""

import copy
import math
import time

import torch
from torch import nn
from torch.nn import functional as F


class Heads(nn.Module):
    def __init__(self, base):
        super().__init__()
        # Private copies keep the memory-mapped baseline untouched.
        self.classif = copy.deepcopy(base.classif)
        self.reg = copy.deepcopy(base.reg)
        self.requires_grad_(False)
        for head in (self.classif, self.reg):
            # Adapt the second hidden projection and its four-group normalization.
            head[4].requires_grad_(True)
            head[5].requires_grad_(True)

    def forward(self, features):
        return self.classif(features), self.reg(features).view(len(features), -1, 2)

    def trainable(self):
        return {name: p for name, p in self.named_parameters() if p.requires_grad}

    def snapshot(self):
        return {k: p.detach().cpu().clone() for k, p in self.trainable().items()}

    @torch.no_grad()
    def restore(self, state):
        params = self.trainable()
        if state.keys() != params.keys():
            raise ValueError("Checkpoint does not match the trainable layers.")
        for k, p in params.items():
            if state[k].shape != p.shape or not torch.isfinite(state[k]).all():
                raise ValueError(f"Invalid checkpoint parameter: {k}")
            p.copy_(state[k])


def gather(offsets, ids):
    return offsets[torch.arange(len(ids)), ids]


def normalized_target(base, ids, degrees):
    # OSV-5M uses different spans to either side of each cell's center.
    delta = degrees / degrees.new_tensor([90.0, 180.0]) - base.cell_center[ids]
    span = torch.where(delta > 0, base.cell_size_up[ids], base.cell_size_down[ids])
    return torch.where(span > 1e-12, delta / span.clamp_min(1e-12), 0.0).clamp(-1.2, 1.2).float()


def decode(base, ids, raw):
    shift = 1.2 * raw.tanh()
    span = torch.where(shift > 0, base.cell_size_up[ids], base.cell_size_down[ids])
    loc = (base.cell_center[ids] + shift * span).clamp(-1, 1)
    return loc * loc.new_tensor([90.0, 180.0])


def haversine_km(predicted, actual):
    p, a = predicted.double().deg2rad(), actual.double().deg2rad()
    d = ((p - a) / 2).sin().square()
    h = (d[:, 0] + p[:, 0].cos() * a[:, 0].cos() * d[:, 1]).clamp(0, 1)
    return 12742 * h.sqrt().asin()


def losses(base, logits, offsets, cells, gps):
    # Training uses the true cell's offset, even if the classifier missed it.
    target = normalized_target(base, cells, gps)
    shift = 1.2 * gather(offsets, cells).tanh()
    ce = F.cross_entropy(logits, cells)
    reg = F.smooth_l1_loss(shift, target, beta=0.1)
    loss = ce + reg
    if not torch.isfinite(loss):
        raise ValueError("Non-finite loss. Training stopped before the next update.")
    return loss, ce, reg


@torch.no_grad()
def evaluate(base, heads, data, batch_size=64):
    heads.eval()
    errors = []
    hits = 0
    average = 0.0
    for start in range(0, len(data), batch_size):
        idx = slice(start, start + batch_size)
        cells, gps = data.cells[idx], data.gps[idx]
        logits, offsets = heads(data.features[idx])
        loss, _, _ = losses(base, logits, offsets, cells, gps)
        average += loss.item() * len(cells)
        # Never use the true cell when computing the final geographic prediction.
        ids = logits.argmax(1)
        hits += (ids == cells).sum().item()
        degrees = decode(base, ids, gather(offsets, ids))
        errors.append(haversine_km(degrees, gps))
    km = torch.cat(errors)
    if not torch.isfinite(km).all():
        raise ValueError("Invalid predicted distance.")
    return {
        "images": len(data),
        "loss": average / len(data),
        "geoscore": (5000 * torch.exp(-km / 1492.7)).mean().item(),
        "median_km": km.quantile(0.5).item(),
        "mean_km": km.mean().item(),
        "cell_accuracy_pct": hits * 100 / len(data),
        "within_25km_pct": (km <= 25).double().mean().item() * 100,
        "within_200km_pct": (km <= 200).double().mean().item() * 100,
    }


def train_epoch(base, heads, data, optimizer, epoch, batch_size):
    heads.train()
    begin = time.perf_counter()
    rng = torch.Generator().manual_seed(2026 + epoch)
    order = torch.randperm(len(data), generator=rng)
    total = torch.zeros(3, dtype=torch.float64)
    steps = math.ceil(len(data) / batch_size)
    for step, idx in enumerate(order.split(batch_size), 1):
        optimizer.zero_grad(set_to_none=True)
        logits, offsets = heads(data.features[idx])
        loss, ce, reg = losses(base, logits, offsets, data.cells[idx], data.gps[idx])
        loss.backward()
        nn.utils.clip_grad_norm_(heads.trainable().values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        total += torch.tensor([loss.item(), ce.item(), reg.item()]) * len(idx)
        if step % 100 == 0:
            print(f"  Epoch {epoch} | update {step}/{steps}", flush=True)
    mean = (total / len(data)).tolist()
    return {
        "loss": mean[0],
        "cell_loss": mean[1],
        "offset_loss": mean[2],
        "updates": steps,
        "seconds": time.perf_counter() - begin,
    }
