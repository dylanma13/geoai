"""One isolated export or timed trial. Invoked by scripts.benchmark."""
import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from ml.inference.osv5m import get_model, transform
from ml.training.dataset import read_image
from ml.training.features import ARCHIVE


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base = get_model()

    def forward(self, pixels):
        return self.base.encode(pixels)


def export(folder, batch):
    import openvino as ov
    model = Encoder().eval()
    # The fused PyTorch transformer fast path is specific to the CPU runtime.
    torch.backends.mha.set_fastpath_enabled(False)
    with torch.no_grad():
        example = torch.zeros(batch, 3, 224, 224)
        program = torch.export.export(model, (example,), strict=False)
        converted = ov.convert_model(program)
        if list(converted.output().shape) != [batch, 1024]:
            raise ValueError("Unexpected encoder output shape")
        ov.save_model(converted, str(folder / "encoder.xml"), compress_to_fp16=False)
    return {"openvino": ov.__version__}


def engine(folder, device):
    if device == "torch":
        model = get_model()
        return lambda x: model.encode(x).numpy().copy(), "PyTorch CPU", ["CPU"]
    import openvino as ov
    strict = device in ("CPU32", "GPU32")
    if strict:
        device = device[:-2]
    core = ov.Core()
    devices = core.available_devices
    if not any(d.split(".")[0] == device for d in devices):
        raise RuntimeError(f"{device} unavailable. Detected {devices}")
    config = {"PERFORMANCE_HINT": "LATENCY"}
    if device == "CPU":
        config["INFERENCE_PRECISION_HINT"] = "f32"
    if strict:
        config.update(EXECUTION_MODE_HINT="ACCURACY", INFERENCE_PRECISION_HINT="f32")
    compiled = core.compile_model(str(folder / "encoder.xml"), device, config)
    if strict:
        hint = compiled.get_property("INFERENCE_PRECISION_HINT")
        if hint != ov.Type.f32 and str(hint).lower() not in ("f32", "float32"):
            raise RuntimeError(f"{device} did not confirm the requested FP32 hint: {hint}")
    actual = list(compiled.get_property("EXECUTION_DEVICES"))
    if not actual or any(d.split(".")[0] != device for d in actual):
        raise RuntimeError(f"Requested {device}, got {actual}")
    name = core.get_property(device, "FULL_DEVICE_NAME")
    request = compiled.create_infer_request()
    def infer(pixels):
        return np.array(request.infer([pixels.numpy()])[compiled.output(0)], dtype=np.float32, copy=True)
    return infer, name, actual


@torch.inference_mode()
def measure(folder, device, batch):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    members = json.loads((folder / "members.json").read_text(encoding="utf-8"))
    start = time.perf_counter()
    infer, name, actual = engine(folder, device)
    setup = time.perf_counter() - start
    vectors = []
    forward = 0.
    with zipfile.ZipFile(ARCHIVE) as archive:
        def load(index):
            images = []
            for member in members[index:index+batch]:
                with read_image(archive, member) as image:
                    images.append(transform(image))
            return torch.stack(images)

        infer(load(0))  # untimed first inference, identical timed photos on all devices
        start = time.perf_counter()
        for index in range(0, len(members), batch):
            x = load(index)
            t = time.perf_counter()
            vector = infer(x)
            forward += time.perf_counter() - t
            if vector.shape != (batch, 1024) or not np.isfinite(vector).all():
                raise ValueError("Invalid encoder output")
            vectors.append(vector)
        elapsed = time.perf_counter() - start
    np.save(folder / "vectors.npy", np.concatenate(vectors), allow_pickle=False)
    return dict(device_name=name, executed_on=actual, setup_seconds=setup,
                photos_per_second=len(members)/elapsed, encoder_per_second=len(members)/forward,
                elapsed_seconds=elapsed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("action", choices=["export", "torch", "CPU", "GPU", "NPU", "GPU32", "CPU32"])
    parser.add_argument("batch", type=int, choices=[1, 4])
    args = parser.parse_args()
    data = (export(args.folder, args.batch) if args.action == "export"
            else measure(args.folder, args.action, args.batch))
    (args.folder / "result.json").write_text(json.dumps(data, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"{type(exc).__name__}: {exc}") from None
