"""Local YOLOX-S COCO street detections and paired crop experiment."""

from hashlib import sha256
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
import torch

from ml.inference.osv5m import transform
from ml.retrieval import affinity, hypotheses
from ml.training.catalog import ROOT

URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx"
MODEL = ROOT / "models" / "street" / "yolox_s.onnx"
SIZE = 35_858_002
DIGEST = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
LABELS = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
}
PRIORITY = {"traffic light", "fire hydrant", "stop sign", "parking meter", "bus", "train"}
WEIGHT = 0.20
VERSION = "yolox-s-v1"


def verify(path):
    if path.stat().st_size != SIZE or sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(f"Unexpected detector file. Move {path} aside and rerun setup.")


def install():
    if MODEL.exists():
        verify(MODEL)
        return
    print(f"Downloading YOLOX-S ({SIZE / 1e6:.1f} MB) from the official release ...", flush=True)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    out = tempfile.NamedTemporaryFile(dir=MODEL.parent, delete=False, suffix=".part")
    temp = Path(out.name)
    try:
        with out, urlopen(URL, timeout=90) as src:
            while block := src.read(1024 * 1024):
                if out.tell() + len(block) > SIZE:
                    raise ValueError("Detector download larger than expected.")
                out.write(block)
        verify(temp)
        temp.replace(MODEL)
    finally:
        temp.unlink(missing_ok=True)


def grid():
    parts = []
    for stride in (8, 16, 32):
        side = 640 // stride
        y, x = np.mgrid[:side, :side]
        parts.append(np.column_stack([x.ravel(), y.ravel(), np.full(side * side, stride)]))
    return np.concatenate(parts).astype(np.float32)


GRID = grid()


def decode(raw, width, height):
    """Decode the raw 0.1.1rc0 export, undo top-left letterbox, suppress overlapping detections."""
    if raw.shape != (8400, 85) or not np.isfinite(raw).all():
        raise ValueError("Invalid YOLOX output")
    cls = raw[:, 5:].argmax(axis=1)
    score = raw[:, 4] * raw[np.arange(len(raw)), cls + 5]
    ids = np.flatnonzero((score >= 0.4) & np.isin(cls, list(LABELS)))
    if not len(ids):
        return []
    stride = GRID[ids, 2:]
    xy = (raw[ids, :2] + GRID[ids, :2]) * stride
    half = np.exp(raw[ids, 2:4].clip(-15, 15)) * stride / 2
    ratio = 640 / max(width, height)
    scale = np.array([max(1, int(width * ratio)), max(1, int(height * ratio))])
    boxes = np.column_stack([(xy - half) / scale, (xy + half) / scale]).clip(0, 1)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-score[ids], kind="stable")
    order = order[area[order] > 0]
    result = []
    while len(order) and len(result) < 25:
        i, rest = order[0], order[1:]
        result.append(
            dict(label=LABELS[int(cls[ids[i]])], score=float(score[ids[i]]), box=boxes[i].tolist())
        )
        overlap = (
            (np.minimum(boxes[i, 2:], boxes[rest, 2:]) - np.maximum(boxes[i, :2], boxes[rest, :2]))
            .clip(0)
            .prod(axis=1)
        )
        iou = overlap / (area[i] + area[rest] - overlap)
        order = rest[iou <= 0.45]
    return result


class Detector:
    def __init__(self):
        if not MODEL.is_file():
            raise ValueError("Run python -m scripts.objects setup first.")
        verify(MODEL)
        import cv2

        cv2.setNumThreads(3)
        self.net = cv2.dnn.readNetFromONNX(str(MODEL))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)

    def detect(self, image):
        import cv2

        w, h = image.size
        ratio = 640 / max(w, h)
        shape = (max(1, int(w * ratio)), max(1, int(h * ratio)))
        bgr = np.asarray(image.convert("RGB"))[:, :, ::-1]
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[: shape[1], : shape[0]] = cv2.resize(bgr, shape, interpolation=cv2.INTER_LINEAR)
        pixels = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
        self.net.setInput(pixels)
        return decode(self.net.forward()[0], w, h)


def plan(size, detections):
    w, h = size
    side = round(0.70 * min(w, h))
    choices = []
    for i, item in enumerate(detections):
        x, y, r, b = item["box"]
        dims = ((r - x) * w, (b - y) * h)
        if min(dims) >= 12 and max(dims) <= side and item["score"] >= 0.5:
            choices.append((item["label"] in PRIORITY, item["score"], i))
    if not choices:
        return dict(objects=detections, target=None, crops=[])
    target = max(choices)[2]
    x, y, r, b = detections[target]["box"]

    def square(cx, cy):
        left = max(0, min(round(cx * w - side / 2), w - side))
        top = max(0, min(round(cy * h - side / 2), h - side))
        return [left, top, left + side, top + side]

    return dict(
        objects=detections,
        target=target,
        crops=[square(0.5, 0.5), square((x + r) / 2, (y + b) / 2)],
    )


@torch.inference_mode()
def zooms(image, record, encoder):
    if not record["crops"]:
        return None
    pixels = torch.stack([transform(image.crop(box)) for box in record["crops"]])
    result = encoder.encode(pixels).cpu().float().contiguous()
    if result.shape != (2, 1024) or not torch.isfinite(result).all():
        raise ValueError("Invalid crop features")
    return result


@torch.inference_mode()
def predict(model, features, pairs):
    if len(features) != len(pairs):
        raise ValueError("One crop decision per photo is required.")
    results = []
    for i, batch in enumerate(features.split(64)):
        loc, _, logits = hypotheses(model, batch)
        utility = (affinity(loc, loc) * logits.softmax(1)[:, None]).sum(-1)
        consensus = loc[torch.arange(len(batch)), utility.argmax(1)]
        out = dict(
            baseline=loc[:, 0],
            consensus=consensus,
            center_zoom=consensus.clone(),
            object_zoom=consensus.clone(),
        )
        subset = pairs[i * 64 : i * 64 + len(batch)]
        hit = [j for j, pair in enumerate(subset) if pair is not None]
        if hit:
            for k, name in enumerate(("center_zoom", "object_zoom")):
                other, _, scores = hypotheses(model, torch.stack([subset[j][k] for j in hit]))
                votes = (affinity(loc[hit], other) * scores.softmax(1)[:, None]).sum(-1)
                joint = (1 - WEIGHT) * utility[hit] + WEIGHT * votes
                out[name][hit] = loc[hit, joint.argmax(1)]
        if not all(torch.isfinite(x).all() for x in out.values()):
            raise ValueError("Invalid predicted coordinates.")
        results.append(out)
    return {k: torch.cat([batch[k] for batch in results]) for k in results[0]}
