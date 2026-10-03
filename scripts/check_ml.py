"""Check a small tensor and an OpenVINO graph without downloading any models."""

import platform

import numpy as np
import openvino as ov
import torch
import torchvision
from openvino import opset13 as ops
from PIL import Image


def main():
    print("Python", platform.python_version())
    print("PyTorch", torch.__version__, "| Torchvision", torchvision.__version__)
    image = Image.new("RGB", (32, 32), "white")
    pixels = torchvision.transforms.functional.to_tensor(image)
    if pixels.shape != (3, 32, 32) or pixels.mean().item() != 1:
        raise RuntimeError("Image conversion failed")
    print("PyTorch image and tensor check passed")

    core = ov.Core()
    print("OpenVINO", ov.__version__)
    print("OpenVINO devices:", ", ".join(core.available_devices))
    x = ops.parameter([1, 3], np.float32, name="rgb")
    graph = ov.Model([ops.relu(x)], [x], "geoai_check")
    model = core.compile_model(graph, "CPU")
    sample = np.array([[-1, 0, 1]], dtype=np.float32)
    result = model([sample])[model.output(0)]
    np.testing.assert_allclose(result, [[0, 0, 1]])
    print("OpenVINO CPU inference passed")
    print("GeoAI ML check passed")


if __name__ == "__main__":
    main()
