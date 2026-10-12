"""Pixel-only reranking with complementary reference views and local density adjustment."""

from pathlib import Path
from functools import lru_cache
import json
import hashlib
import numpy as np
import torch
from torch.nn.functional import normalize
from ml.inference import atlas as at, compass as cp, precision as pr, regional

BANK = Path(__file__).with_suffix(".npz")
TABLE = BANK.with_suffix(".json")
CHANNELS = (7, 6, 2, 4, 1)


def mix(x, extras, amount):
    # Shift the common context. Preserve the relative crop differences.
    if not amount or extras is None:
        return x
    old = (x * x.new_tensor(regional.VIEWS)[None, :, None]).sum(1)
    return x + amount * (extras.mean(1) - old)[:, None]


def signature(model, x):
    h = model.classif[:-2](x.flatten(0, 1)).reshape(len(x), 4, -1)

    def signals(t):
        a, b, c, d = t.unbind(1)
        return (
            torch.stack(
                [
                    (a - b).norm(dim=1),
                    (a - c).norm(dim=1),
                    (a - d).norm(dim=1),
                    (c - d).norm(dim=1),
                    (a - (c + d) * 0.5).norm(dim=1),
                    (b - (c + d) * 0.5).norm(dim=1),
                    a.norm(dim=1),
                    b.norm(dim=1),
                    c.norm(dim=1),
                    d.norm(dim=1),
                ],
                1,
            )
            .clamp_min(1e-8)
            .log()
        )

    return torch.cat([signals(x), signals(h)], 1)


def pack(model, x, y, groups, cells, extras=None, amount=0.0):
    desc = cp.describe(model, mix(x, extras, amount))
    saved = cp.pack(desc, y, groups, torch.zeros(len(x), dtype=torch.bool), cells)
    saved["cues"] = signature(model, x).numpy()
    return saved


def ridge(rows, group):
    # Linear prediction of the shared component of each descriptor. A
    # different penalty is used for each gallery size and descriptor width.
    n, d = rows.shape
    counts = group.bincount().float()
    means = rows.new_zeros(len(counts), d).index_add_(0, group, rows) / counts[:, None]
    within = rows - means[group]
    gram = rows.T @ rows
    proj = torch.linalg.solve(gram + torch.eye(d) * (0.5 * n / 5369), gram - within.T @ within)
    return proj, normalize(rows @ proj).T.contiguous()


def unpack(data):
    bank = cp.unpack(data)
    points, group, layers = bank[:3]
    proj = [ridge(layers[j][1].T, group) for j in CHANNELS]
    cues = torch.from_numpy(data["cues"])
    mean, std = cues.mean(0), cues.std(0).clamp_min(1e-5)
    return bank, proj, ((cues - mean) / std, mean, std)


def similarities(model, x, desc, table):
    bank, proj, scale = table
    raw, white, logits, lda = cp.similarities(desc, bank)
    ridges = [
        normalize((desc[j] - bank[2][j][0]) @ p) @ ref
        for j, (p, ref) in zip(CHANNELS, proj, strict=True)
    ]
    cues, mean, std = scale
    vals = (signature(model, x) - mean) / std
    return raw, white, logits, lda, ridges, vals


def prepare(reg, ad, sims, table, blocked=None):
    bank, _, scales = table
    raw, w, z, lda, extra, vals = sims
    # Blend linear group predictions with the scene metric for retrieval.
    # Keep all views separate in the final vote.
    adjusted = list(raw)
    adjusted[0] = 0.55 * raw[0] + 0.45 * extra[0]
    adjusted[7] = 0.6 * raw[7] + 0.4 * extra[0]
    metric = list(w)
    metric[6] = 0.54 * w[6] + 0.46 * extra[1]
    p, r, near, ix, same = cp.prepare(reg, ad, (adjusted, metric, z, lda), bank, blocked)
    group = bank[1]
    src = group[ix]
    size = bank[3][src]
    more = []
    for mat in [*extra, raw[0], raw[7], w[6]]:
        top = mat.gather(1, ix)
        total = mat.new_zeros(len(ix), len(bank[3])).scatter_add_(1, group.expand_as(mat), mat)
        rest = (total.gather(1, src) - top) / (size - 1).clamp_min(1).sqrt()
        more += [top, top - top.mean(1, keepdim=True), rest]
    delta = (vals[:, None] - scales[0][ix]).abs().clamp_max(6)
    for t in (delta[:, :, :6], delta[:, :, 6:10], delta[:, :, 10:16], delta[:, :, 16:]):
        more += [t.mean(2), t.amax(2)]
    # Verify that related references also agree about this particular scene.
    distances = regional.distances(near)
    for width in (150, 1200):
        local = (-distances / width).exp()
        for mat in (extra[0], extra[1]):
            weights = (mat.gather(1, ix) * 18).softmax(1)
            more.append(at.log(at.support(local, weights)).clamp_min(-9))
    # Keep the final 15 geographic columns isolated from the visual branch.
    p = torch.cat([p[:, :, :-15], torch.stack(more, 2), p[:, :, -15:]], 2)
    return p, r, near, ix, same


def extra_pixels(image, name):
    """A bounded set of deterministic, pixel-only transforms."""
    from PIL import Image, ImageOps
    from ml.inference.osv5m import transform
    from ml.inference.detail import detail_tensor

    resize = Image.Resampling.BICUBIC
    w, h = image.size
    if name == "wide":
        return detail_tensor(image)[None]
    if name == "scene":
        return transform(image.resize((224, 224), resize))[None]
    if name == "road":
        return transform(image.crop((0, round(0.31 * h), w, h)).resize((280, 224), resize))[None]
    if name == "flip":
        return transform(ImageOps.mirror(image))[None]
    if name == "neutral":
        return transform(ImageOps.autocontrast(image, cutoff=0.7))[None]
    if name == "far":
        return transform(
            image.crop((0, int(0.17 * h), w, max(1, int(0.78 * h)))).resize((336, 224), resize)
        )[None]
    if name == "tile":
        return torch.stack(
            [
                transform(
                    image.crop(
                        (
                            int(w * x),
                            int(h * y),
                            max(1, int(w * (x + 0.55))),
                            max(1, int(h * (y + 0.55))),
                        )
                    )
                )
                for x, y in [(0, 0.18), (0.45, 0.18)]
            ]
        )
    raise ValueError("Unknown extra view.")


@torch.inference_mode()
def encode(base, image, names, wide=None):
    from ml.inference.detail import detail_encode

    outputs = {}
    small = [n for n in names if n != "wide"]
    if small:
        batch = [extra_pixels(image, name) for name in small]
        lengths = [len(v) for v in batch]
        raw = torch.cat([base.encode(t) for t in torch.cat(batch).split(4)])
        outputs.update(zip(small, raw.split(lengths), strict=True))
    if "wide" in names:
        outputs["wide"] = (
            wide if wide is not None else detail_encode(base, extra_pixels(image, "wide"))
        )
    return torch.cat([outputs[n] for n in names])[None]


def extra_pack(tuned, x, extra):
    # The transformed global scene and the change in representation from
    # the regular crops convey very different evidence.
    h, main = pr.vectors(tuned, x)
    e = extra.mean(1)
    side = tuned.classif[:-2](e)
    data = {}
    for k, v in enumerate((side, e - main)):
        mu = v.mean(0)
        z = v - mu
        data[f"extra_center{k}"] = mu.numpy()
        data[f"extra_ref{k}"] = (
            (127 * z / z.abs().amax(1, keepdim=True).clamp_min(1e-7)).round().to(torch.int8).numpy()
        )
    return data


def extend(data, bank):
    layers = []
    for k in range(2):
        mu = torch.from_numpy(data[f"extra_center{k}"])
        v = normalize(torch.from_numpy(data[f"extra_ref{k}"]).float())
        layers.append((mu, v.T.contiguous(), *ridge(v, bank[0][1]), *cp.whiten(v, bank[0][1])))
    return layers


def enriched(tuned, x, extra, desc, bank, side):
    raw, w, z, lda, ridges, cues = similarities(tuned, x, desc, bank)
    e = extra.mean(1)
    head = tuned.classif[:-2](e)
    logits = tuned.classif[-2:](head).log_softmax(1)
    sims = []
    for q, (mu, rows, p, r, m, f) in zip((head, e - desc[1]), side, strict=True):
        d = q - mu
        sims.extend([normalize(d) @ rows, normalize(d @ p) @ r, normalize(d @ m) @ f])
    h, v = bank[0][2][:2]
    sims.extend([normalize(head - h[0]) @ h[1], normalize(e - v[0]) @ v[1]])
    # Use evidence from extra fields of view to broaden the retrieval shortlist.
    adj = list(raw)
    adj[0] = 0.64 * raw[0] + 0.24 * sims[0] + 0.12 * sims[1]
    adj[7] = 0.70 * raw[7] + 0.15 * sims[1] + 0.15 * sims[6]
    new = list(w)
    new[1] = 0.66 * w[1] + 0.17 * sims[2] + 0.17 * sims[5]
    new[4] = 0.75 * w[4] + 0.25 * sims[4]
    return (adj, new, z, lda, ridges, cues), sims, logits, raw[0], raw[7]


def evidence(reg, ad, inputs, bank, blocked=None):
    base, sims, logits, old, mean = inputs
    p, r, points, ix, same = prepare(reg, ad, base, bank, blocked)
    gallery = bank[0]
    cells, top, weights, _ = gallery[6]
    src = gallery[1][ix]
    size = gallery[3][src]
    columns = []
    for t in [*sims, old, mean]:
        scores = t.gather(1, ix)
        total = t.new_zeros(len(ix), len(gallery[3])).scatter_add_(1, gallery[1].expand_as(t), t)
        rest = (total.gather(1, src) - scores) / (size - 1).clamp_min(1).sqrt()
        columns.extend([scores, scores - scores.mean(1, keepdim=True), rest])
    q = torch.arange(len(p))[:, None]
    vote = logits[q, cells[ix]]
    agreement = logits[q[:, :, None], top[ix]]
    columns.extend(
        [
            vote,
            vote - logits.amax(1, keepdim=True),
            vote - base[2][q, cells[ix]],
            agreement[:, :, 0],
            at.log((agreement.exp() * weights[ix]).sum(2)),
        ]
    )
    context = torch.stack(columns, 2)
    return torch.cat([p[:, :, :-15], context, p[:, :, -15:]], 2), r, points, ix, same


def restore_data(data):
    with (
        np.load(cp.BANK, allow_pickle=False) as sibling,
        np.load(at.BANK, allow_pickle=False) as first,
    ):
        for j in range(8):
            name = f"ref{j}"
            data[name] += sibling[name]
            if j < 7:
                data[name][: len(first[name])] += first[name]
    return data


def load_voters(parts):
    models = []
    for part in parts:
        net = cp.Voter(part.get("cols", 134), 15, part["width"])
        weights = {k: torch.tensor(v, dtype=torch.float32) for k, v in part["weights"].items()}
        net.load_state_dict(weights, strict=True)
        models.append((part["cfg"], net.eval().requires_grad_(False)))
    if not models:
        raise ValueError("Missing Meridian voter weights.")
    return models


@lru_cache(maxsize=1)
def settings():
    cfg = json.loads(TABLE.read_text(encoding="utf-8"))
    if (
        cfg.get("format") != 1
        or cfg.get("epoch") != 2
        or any(
            hashlib.sha256(file.read_bytes()).hexdigest() != cfg[key]
            for file, key in [
                (BANK, "sha256"),
                (cp.BANK, "compass_sha256"),
                (at.BANK, "atlas_sha256"),
            ]
        )
    ):
        raise ValueError("Meridian requires matching Atlas, Compass and Meridian files.")
    with np.load(BANK, allow_pickle=False) as source:
        data = restore_data(dict(source))
    bank = unpack(data)
    coords = bank[0][0]
    if (
        len(coords) != cfg["references"]
        or (coords.abs() > torch.tensor([90, 180])).any()
        or not bank[0][-1].isfinite().all()
        or not bank[2][0].isfinite().all()
    ):
        raise ValueError("Invalid Meridian bank.")
    if cfg.get("extra_models"):
        cfg["_side"] = extend(data, bank)
        cfg["_extra"] = load_voters(cfg["extra_models"])
    return cfg, bank, load_voters(cfg["models"])


def compute(model, x, reg, ad, bank, nets, bonus, alternative=None):
    desc = cp.describe(model, x if alternative is None else alternative)
    sims = similarities(model, x, desc, bank)
    block = prepare(reg, ad, sims, bank)
    return cp.adjust(at.distribution(reg, block, nets, bonus))


@torch.inference_mode()
def rank(model, x, reg, ad):
    if x.ndim != 3 or x.shape[1:] != (4, 1024) or not len(x) or not x.isfinite().all():
        raise ValueError("Meridian requires four finite embeddings per photo.")
    cfg, bank, nets = settings()
    result = compute(model, x, reg, ad, bank, nets, cfg["bonus"])
    prob = pr.confidence(pr.indicators(result, ad, reg, x), cfg["coverage"])
    return result, prob


def blend(first, second, scale, bonus):
    pts = torch.cat([first[1], second[1]], 1)
    mass = torch.cat([first[3] * (1 - scale), second[3] * scale], 1)
    return cp.adjust(at.decide(pts, at.kernel(pts), mass, bonus))


@torch.inference_mode()
def more(base, tuned, x, scored, extra, ranked):
    cfg, bank, nets = settings()
    if (
        extra.shape != (len(x), len(cfg["views"]) + cfg["views"].count("tile"), 1024)
        or not extra.isfinite().all()
    ):
        raise ValueError("Inconsistent Deep scan views.")
    ad, reg = scored["adaptive"], scored["regional"]
    if "_side" in cfg:
        data = enriched(tuned, x, extra, cp.describe(tuned, x), bank, cfg["_side"])
        block = evidence(reg, ad, data, bank)
        other = cp.adjust(at.distribution(reg, block, cfg["_extra"], cfg["bonus"]))
        if cfg["deep_weight"] == 1.0:
            return other
        return blend(ranked, other, cfg["deep_weight"], cfg["bonus"])
    enhanced = mix(x, extra, cfg["mix"])
    other = compute(tuned, x, reg, ad, bank, nets, cfg["bonus"], enhanced)
    return blend(ranked, other, cfg["deep_weight"], cfg["bonus"])


@torch.inference_mode()
def scan(base, tuned, image, x, scored, wide, ranked):
    extra = encode(base, image, settings()[0]["views"], wide)
    return more(base, tuned, x, scored, extra, ranked)
