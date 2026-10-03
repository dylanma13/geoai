"""CPU inference for osv5m/baseline. See third_party/OSV5M-LICENSE.txt.

The checkpoint includes the vision transformer, two heads and the cell geometry.
We use PyTorch's standard pre-norm transformer to avoid fetching a second CLIP.
"""
from functools import lru_cache

import torch
from torch import nn
from torchvision import transforms as T

from .weights import WEIGHTS, verify

CELLS = 11_399
transform = T.Compose([
    T.Resize(224, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
])


def head(outputs):
    return nn.Sequential(
        nn.LayerNorm(1024),
        nn.Linear(1024, 1024), nn.GroupNorm(4, 1024), nn.GELU(),
        nn.Linear(1024, 512), nn.GroupNorm(4, 512), nn.GELU(),
        nn.Linear(512, outputs),
    )


def transformer_weights(state, prefix):
    """Match CLIP's separate projections to PyTorch's packed Q, K, V."""
    params = {}
    for kind in ("weight", "bias"):
        params["self_attn.in_proj_" + kind] = torch.cat([
            state[f"{prefix}self_attn.{q}_proj.{kind}"] for q in "qkv"
        ])
        for dst, src in (
            ("self_attn.out_proj", "self_attn.out_proj"), ("norm1", "layer_norm1"),
            ("norm2", "layer_norm2"), ("linear1", "mlp.fc1"), ("linear2", "mlp.fc2"),
        ):
            params[f"{dst}.{kind}"] = state[f"{prefix}{src}.{kind}"]
    return params


class GeoModel(nn.Module):
    def __init__(self, state):
        super().__init__()
        p = "model.backbone.clip.vision_model."
        with torch.device("meta"):  # allocate directly from weights, no random 1.3 GB copy
            self.patch = nn.Conv2d(3, 1024, 14, stride=14, bias=False)
            self.norm = nn.LayerNorm(1024)
            self.layers = nn.ModuleList(
                nn.TransformerEncoderLayer(1024, 16, 4096, dropout=0, activation="gelu",
                                           batch_first=True, norm_first=True) for _ in range(24)
            )
            self.classif = head(CELLS)
            self.reg = head(CELLS * 2)

        def load(module, prefix):
            params = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
            module.load_state_dict(params, strict=True, assign=True)

        load(self.patch, p + "embeddings.patch_embedding.")
        load(self.norm, p + "pre_layrnorm.")
        load(self.classif, "model.mid.classif.")
        load(self.reg, "model.mid.reg.")
        self.register_buffer("cls", state[p + "embeddings.class_embedding"])
        self.register_buffer("positions", state[p + "embeddings.position_embedding.weight"])
        for i, layer in enumerate(self.layers):
            params = transformer_weights(state, f"{p}encoder.layers.{i}.")
            layer.load_state_dict(params, strict=True, assign=True)
        for name in ("cell_center", "cell_size_up", "cell_size_down"):
            self.register_buffer(name, state["model.head." + name])

    def encode(self, pixels):
        patches = self.patch(pixels).flatten(2).transpose(1, 2)
        features = torch.cat((self.cls.expand(len(pixels), 1, -1), patches), dim=1)
        features = self.norm(features + self.positions)
        for layer in self.layers:
            features = layer(features)
        # The geolocation heads take the first token before CLIP's pooling layer.
        return features[:, 0]

    def forward(self, pixels):
        first = self.encode(pixels)
        return self.classif(first), self.reg(first)

    @torch.inference_mode()
    def predict(self, image):
        logits, offsets = self(transform(image).unsqueeze(0))
        ids = logits[0].topk(3).indices
        shift = 1.2 * offsets.view(-1, 2)[ids].tanh()
        span = torch.where(shift > 0, self.cell_size_up[ids], self.cell_size_down[ids])
        normalized = (self.cell_center[ids] + span * shift).clamp(-1, 1)
        degrees = normalized * torch.tensor([90., 180.])
        if not torch.isfinite(degrees).all():
            raise ValueError("Non-finite coordinates")
        return degrees.tolist()


@lru_cache(maxsize=1)
def get_model():
    verify(WEIGHTS)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True, mmap=True)
    return GeoModel(state).eval()
