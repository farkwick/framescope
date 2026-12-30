"""Local-only zero-shot audio/text matching. Never load repository code."""

from importlib import import_module
from pathlib import Path
from typing import Protocol

import numpy as np

from .acceleration import prefer_cuda


class AudioMatcher(Protocol):
    model: str

    def scores(self, wave48: np.ndarray, prompts: tuple[str, ...]) -> np.ndarray: ...


class Clap:
    def __init__(self, path: Path):
        if not path.is_dir():
            raise ValueError("Expected a local CLAP directory")
        self.model = "clap:" + path.name
        try:
            self.torch = import_module("torch")
            transformers = import_module("transformers")
            self.processor = transformers.ClapProcessor.from_pretrained(
                str(path), local_files_only=True
            )
            self.net = transformers.ClapModel.from_pretrained(
                str(path), local_files_only=True
            ).eval()
        except ImportError as exc:
            raise RuntimeError(
                "Install the audio model dependencies (torch and transformers)"
            ) from exc
        self.device = prefer_cuda(self.torch, self.net)
        self.text: dict[tuple[str, ...], np.ndarray] = {}

    def scores(self, wave48: np.ndarray, prompts: tuple[str, ...]) -> np.ndarray:
        try:
            return self._scores(wave48, prompts)
        except self.torch.cuda.OutOfMemoryError:
            if self.device != "cuda":
                raise
            self.net.to("cpu")
            self.device = "cpu"
        return self._scores(wave48, prompts)

    def _scores(self, wave48: np.ndarray, prompts: tuple[str, ...]) -> np.ndarray:
        with self.torch.inference_mode():
            if prompts not in self.text:
                tokens = self.processor.tokenizer(
                    list(prompts), padding=True, return_tensors="pt"
                )
                vector = self.net.get_text_features(**tokens.to(self.device)).cpu().numpy()
                self.text[prompts] = vector / np.maximum(
                    np.linalg.norm(vector, axis=1, keepdims=True), 1e-9
                )
            spec = self.processor.feature_extractor(
                wave48, sampling_rate=48000, return_tensors="pt"
            )
            audio = self.net.get_audio_features(**spec.to(self.device)).cpu().numpy()[0]
            return self.text[prompts] @ (audio / max(np.linalg.norm(audio), 1e-9))
