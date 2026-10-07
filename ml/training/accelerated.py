"""Lazy OpenVINO encoder for an explicitly qualified training run."""

import gc
from pathlib import Path
import tempfile

import torch

from .bench_worker import engine
from .features import RUNS


class AcceleratedEncoder:
    def __init__(self, profile, export):
        self.profile = profile
        self.batch = profile["batch"]
        self.export = export
        self.infer = None
        self.temp = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.infer = None
        if self.temp:
            # Release the mapped encoder before removing the temporary files on Windows.
            gc.collect()
            self.temp.cleanup()

    def prepare(self):
        print(f"Preparing {self.profile['label']} ...", flush=True)
        self.temp = tempfile.TemporaryDirectory(dir=RUNS)
        folder = Path(self.temp.name)
        self.export(folder, "export", self.batch, 600)
        self.infer, name, actual = engine(folder, self.profile["action"])
        if name != self.profile["device_name"] or actual != self.profile["executed_on"]:
            raise ValueError("Hardware changed. Rerun python -m scripts.accelerate.")

    def encode(self, pixels):
        if self.infer is None:
            self.prepare()
        results = []
        for part in pixels.split(self.batch):
            n = len(part)
            if n < self.batch:
                # The last partial batch is padded for the static graph only.
                part = torch.cat([part, part[-1:].expand(self.batch - n, -1, -1, -1)])
            out = torch.from_numpy(self.infer(part))
            if out.shape != (self.batch, 1024) or not torch.isfinite(out).all():
                raise ValueError("Invalid OpenVINO features. No changes to the current batch.")
            results.append(out[:n])
        return torch.cat(results)
