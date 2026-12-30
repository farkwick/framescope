"""Local, replaceable source separators. No automatic weight downloads."""

import json
from fractions import Fraction
from importlib import import_module
from pathlib import Path
from typing import Protocol

import numpy as np

from .acceleration import prefer_cuda


class Separator(Protocol):
    model: str

    def split(self, stereo44: np.ndarray) -> dict[str, np.ndarray]: ...


class HTDemucs:
    def __init__(self, path: Path):
        if not path.is_file():
            raise ValueError("Missing HTDemucs safetensors")
        self.model = "htdemucs:" + path.name
        try:
            self.torch = import_module("torch")
            self.apply = import_module("demucs.apply").apply_model
            factory = import_module("demucs.htdemucs").HTDemucs
            safe = import_module("safetensors")
        except ImportError as exc:
            raise RuntimeError("Install demucs, torch and safetensors") from exc
        with safe.safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if meta.get("klass") != "demucs.htdemucs.HTDemucs":
                raise ValueError("Expected HTDemucs metadata")
            args = json.loads(meta["kwargs"])
            if args.get("samplerate") != 44100 or args.get("audio_channels") != 2:
                raise ValueError("Expected 44.1k stereo model")
            size = args["segment"]
            if isinstance(size, dict):
                args["segment"] = Fraction(size["numerator"], size["denominator"])
            self.net = factory(**args).eval()
            names = f.keys()
            self.net.load_state_dict({k: f.get_tensor(k) for k in names})
        self.device = prefer_cuda(self.torch, self.net)

    def split(self, stereo44: np.ndarray) -> dict[str, np.ndarray]:
        try:
            return self._split(stereo44)
        except self.torch.cuda.OutOfMemoryError:
            if self.device != "cuda":
                raise
            self.net.to("cpu")
            self.device = "cpu"
        return self._split(stereo44)

    def _split(self, stereo44: np.ndarray) -> dict[str, np.ndarray]:
        with self.torch.inference_mode():
            mix = self.torch.from_numpy(stereo44)
            ref = mix.mean(0)
            std = ref.std(unbiased=False)
            if float(std) < 1e-7:
                std = mix.std(unbiased=False).clamp_min(1e-7)
            out = self.apply(
                self.net,
                ((mix - ref.mean()) / std)[None],
                shifts=0,
                overlap=0.25,
                device=self.device,
            )[0]
            return dict(zip(self.net.sources, (out.cpu() * std + ref.mean()).numpy()))
