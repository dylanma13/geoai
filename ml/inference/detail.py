"""Optional 392 x 252 view with bicubic interpolation of the CLIP position grid."""

from PIL import Image
import torch
from torch.nn import functional as F

from ml.inference.osv5m import transform


def detail_tensor(image):
    w, h = image.size
    width, height = (392, 252) if w >= h else (252, 392)
    ratio = width / height
    # Keep most of the field of view while limiting stretch on panoramas.
    if w / h > ratio * 1.12:
        span = max(1, round(h * ratio * 1.12))
        left = (w - span) // 2
        image = image.crop((left, 0, left + span, h))
    elif h / w > 1.12 / ratio:
        span = max(1, round(w * 1.12 / ratio))
        top = (h - span) // 2
        image = image.crop((0, top, w, top + span))
    resized = image.resize((width, height), Image.Resampling.BICUBIC)
    return transform.transforms[3](transform.transforms[2](resized))


@torch.inference_mode()
def detail_encode(model, pixels):
    patches = model.patch(pixels)
    h, w = patches.shape[-2:]
    grid = model.positions[1:].reshape(16, 16, -1).permute(2, 0, 1)[None]
    resized = F.interpolate(grid, size=(h, w), mode="bicubic", align_corners=False)
    positions = torch.cat((model.positions[:1], resized[0].flatten(1).T))
    tokens = torch.cat(
        (model.cls.expand(len(pixels), 1, -1), patches.flatten(2).transpose(1, 2)), 1
    )
    x = model.norm(tokens + positions)
    for layer in model.layers:
        x = layer(x)
    output = x[:, 0].contiguous()
    if not torch.isfinite(output).all():
        raise ValueError("Invalid detail features.")
    return output
