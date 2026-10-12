"""Atlas. Compare a photo with a frozen development bank, then vote on a sphere."""

from functools import lru_cache
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize

from ml.inference import precision as pr, regional
from ml.views import select

BANK = Path(__file__).with_name("atlas.npz")
TABLE = Path(__file__).with_name("atlas.json")
COUNT = 48


def describe(model, x):
    h, v = pr.vectors(model, x)
    a, b, c, d = x.unbind(1)
    return (h, v, model.classif[:3](v), (c + d) * 0.5 - a, b - a, x.std(1), c - d)


def pack(desc, coords, groups):
    # Store only coarse reference locations and anonymous grouping indices.
    result = {
        "points": (coords.double() * 10).round().short().numpy(),
        "group": torch.unique(groups, return_inverse=True)[1].short().numpy(),
    }
    for j, v in enumerate(desc):
        mu = v.mean(0)
        z = v - mu
        result[f"center{j}"] = mu.numpy()
        result[f"ref{j}"] = (
            (127 * z / z.abs().amax(1, keepdim=True).clamp_min(1e-8)).round().to(torch.int8).numpy()
        )
    return result


def unpack(z):
    gps = torch.from_numpy(z["points"]).double() / 10
    group = torch.from_numpy(z["group"]).long()
    refs = []
    for j in range(7):
        mean = torch.from_numpy(z[f"center{j}"]).float()
        data = normalize(torch.from_numpy(z[f"ref{j}"]).float()).T.contiguous()
        refs.append((mean, data))
    return gps, group, refs


def support(k, w):
    return (k @ w.unsqueeze(2)).squeeze(2)


def log(x):
    return x.clamp_min(1e-8).log()


def prepare(reg, ad, desc, bank, blocked=None):
    """No photo identifier, query GPS, user or camera information at inference."""
    pin, pts, _, mass = reg
    gps, group, refs = bank
    sims = [normalize(w - m) @ v for w, (m, v) in zip(desc, refs, strict=True)]
    sim = 0.52 * sims[0] + 0.27 * sims[2] + 0.15 * sims[1] + 0.06 * sims[3]
    if blocked is not None:
        sim.masked_fill_(blocked, -8)
    score, ix = sim.topk(COUNT, 1)
    matched = gps[ix]
    # Each matched photo can now introduce a location, even outside the shortlist.
    src = group[ix]
    same = (src[:, :, None] == src[:, None, :]).float()
    simsel = [s.gather(1, ix) for s in sims]

    def stats(s):
        return [s, s - s[:, :1], s - s.mean(1, keepdim=True)]

    p = stats(score) + simsel + [s - s.mean(1, keepdim=True) for s in simsel[:4]]
    p += [
        log(same.sum(2)),
        (same * score[:, None]).amax(2),
        log(support(same, (score * 22).softmax(1))),
    ]
    for v in (simsel[0], simsel[2], simsel[3], simsel[5]):
        p.append((same * v[:, None]).amax(2))
    cross = pr.km(matched, pts)
    near = pr.km(torch.stack([pin, ad], 1), matched)
    d = regional.distances(pts)
    refd = regional.distances(matched)
    peak = mass.amax(1, keepdim=True)
    ar = pr.km(ad[:, None], pts)[:, 0]
    r = [
        log(mass).clamp_min(-15),
        mass,
        log(mass / peak).clamp_min(-10),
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
            log(support(a, mass)).clamp_min(-10),
            support(a, mass),
            (same * b).sum(2).log1p(),
            log(support(b, (score * 24).softmax(1))),
        ]
        r += [
            support(c, mass),
            log(support(c, mass)).clamp_min(-10),
            log(support(a.transpose(1, 2), (score * 24).softmax(1)) + 0.01),
        ]
    return torch.stack(p, 2), torch.stack(r, 2), matched, ix, same


class Mixer(nn.Module):
    """Convert match strength and local support to a distribution over pins."""

    def __init__(self, cols=36, regional_cols=15, width=40):
        super().__init__()

        def network(n, k):
            return nn.Sequential(
                nn.Linear(n, width),
                nn.SiLU(),
                nn.Linear(width, width // 2),
                nn.SiLU(),
                nn.Linear(width // 2, k),
            )

        self.match = network(cols, 3)
        self.local = network(regional_cols + 9, 1)
        self.extra = network(cols + 9, 1)

    def forward(self, p, r, mass, kernel, same):
        n = r.shape[1]
        raw, priority, group = self.match(p).unbind(2)
        weights = (raw + 0.6 * p[:, :, 0]).softmax(1)
        affinity = kernel[:, :, n:]
        signals = []
        for k in (1, 4, 18):
            geo = affinity.pow(k)
            vote = support(geo, weights)
            signals.extend([vote, (vote + 0.003).log() * 0.35])
        group_mass = support(same, weights)
        cluster = (group_mass.clamp_min(1e-8).log() + group).softmax(1)
        signals.append((support(affinity.pow(3), cluster) + 0.003).log() * 0.35)
        signals.append((support(affinity.pow(3), priority.softmax(1)) + 0.003).log() * 0.35)
        signals.append((weights * group_mass).sum(1, keepdim=True).expand(-1, kernel.size(1)))
        side = torch.stack(signals, 2)
        regional_logit = log(mass) + self.local(torch.cat([r, side[:, :n]], 2)).squeeze(2)
        ref_logit = log(weights) - 1 + self.extra(torch.cat([p, side[:, n:]], 2)).squeeze(2)
        return torch.cat([regional_logit, ref_logit], 1).softmax(1), raw


def kernel(points):
    return (-regional.distances(points) / regional.SCALE).exp()


def decide(points, k, mass, bonus=0.06):
    u = support(k, mass)
    local = support(k.pow(12), mass)
    anchor = k[torch.arange(len(points)), u.argmax(1)]
    u = u + bonus * local * (anchor > 0.78)
    return pr.refine((select(points, u), points, u, mass))


def build_models(config):
    nets = []
    for part in config["models"]:
        model = Mixer()
        weights = {
            name: torch.tensor(w, dtype=torch.float32) for name, w in part["weights"].items()
        }
        model.load_state_dict(weights, strict=True)
        model.requires_grad_(False)
        nets.append((part["cfg"], model.eval()))
    if not nets:
        raise ValueError("Missing Atlas parameters.")
    return nets


@lru_cache(maxsize=1)
def settings():
    cfg = json.loads(TABLE.read_text(encoding="utf-8"))
    if cfg.get("format") != 1 or hashlib.sha256(BANK.read_bytes()).hexdigest() != cfg["sha256"]:
        raise ValueError("Atlas reference bank does not match the installed model.")
    with np.load(BANK, allow_pickle=False) as z:
        bank = unpack(z)
    if len(bank[0]) != cfg["references"] or (bank[0].abs() > torch.tensor([90, 180])).any():
        raise ValueError("Invalid Atlas geography.")
    return cfg, bank, build_models(cfg)


def distribution(reg, block, nets, bonus):
    p, r, matches, ix, same = block
    mass, top = reg[3].topk(32, 1)
    q = torch.arange(len(r))[:, None]
    pts = torch.cat([reg[1][q, top].double(), matches.double()], 1)
    k = kernel(pts)

    def std(x, config):
        mu, sigma = config
        return ((x - x.new_tensor(mu)) / x.new_tensor(sigma)).clamp(-6, 6)

    probs = []
    for config, net in nets:
        scores, _ = net(std(p, config["p"]), std(r[q, top], config["r"]), mass, k, same)
        probs.append(scores)
    prob = torch.stack(probs).mean(0)
    if not prob.isfinite().all():
        raise ValueError("Non-finite Atlas support.")
    return decide(pts, k, prob, bonus)


@torch.inference_mode()
def rank(model, x, reg, ad):
    if x.ndim != 3 or x.shape[1:] != (4, 1024) or not len(x) or not x.isfinite().all():
        raise ValueError("Atlas needs four valid embeddings per photo.")
    cfg, bank, nets = settings()
    block = prepare(reg, ad, describe(model, x), bank)
    result = distribution(reg, block, nets, cfg["bonus"])
    signal = pr.indicators(result, ad, reg, x)
    return result, pr.confidence(signal, cfg["coverage"])
