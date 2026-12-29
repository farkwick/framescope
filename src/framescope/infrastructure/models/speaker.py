from importlib import import_module
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    model: str

    def embedding(self, mono16: np.ndarray) -> np.ndarray | None: ...


class SherpaSpeaker:
    def __init__(self, path: Path):
        if not path.is_file():
            raise ValueError("Missing speaker embedding model")
        try:
            sherpa = import_module("sherpa_onnx")
        except ImportError as exc:
            raise RuntimeError("Install sherpa-onnx for speaker embeddings") from exc
        self.model = path.name
        self.net = sherpa.SpeakerEmbeddingExtractor(
            sherpa.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=2)
        )

    def embedding(self, mono16: np.ndarray) -> np.ndarray | None:
        stream = self.net.create_stream()
        stream.accept_waveform(16000, mono16)
        stream.input_finished()
        if not self.net.is_ready(stream):
            return None
        return np.asarray(self.net.compute(stream))
