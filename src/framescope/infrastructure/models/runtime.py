from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from .registry import Manifest, ModelUnavailable, Registry
from .speech import SpeechSession
from .storage import ModelStore

Device = Literal["auto", "cpu", "cuda"]


class Session(Protocol):
    @property
    def device(self) -> str: ...
    @property
    def inputs(self) -> tuple[str, ...]: ...
    @property
    def outputs(self) -> tuple[str, ...]: ...
    def run(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]: ...
    def close(self) -> None: ...


class IncompleteVisionOutput(ModelUnavailable):
    """Generation ended before a complete structured answer was available."""


class VisionSession(Protocol):
    @property
    def model(self) -> str: ...
    def generate(self, images: list[bytes], prompt: str, schema: dict[str, Any]) -> str: ...


class Provider(Protocol):
    def load(self, manifest: Manifest, path: Path, device: Device) -> Session: ...


class Runtime:
    """An explicit session lifetime permits repeated inference without a global cache."""

    def __init__(
        self,
        registry: Registry | None = None,
        *,
        providers: Mapping[str, Provider] | None = None,
    ):
        from .providers import OnnxProvider

        self.registry = registry or Registry()
        self.store = ModelStore(self.registry)
        self.providers: dict[str, Provider] = {"onnx": OnnxProvider()}
        if providers:
            self.providers.update(providers)

    def speech(self, path: Path) -> SpeechSession:
        from .providers.whisper import FasterWhisper

        return FasterWhisper(path)

    def vision(self, model: str = "qwen3-vl:4b", *, port: int = 11434) -> VisionSession:
        from .providers.ollama import OllamaVision

        session = OllamaVision(model, port=port)
        session.check()
        return session

    @contextmanager
    def open(self, key: str, *, device: Device = "auto") -> Iterator[Session]:
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("Expected device auto, cpu or cuda")
        model = self.registry.get(key)
        provider = self.providers.get(model.backend)
        if provider is None:
            raise ModelUnavailable(f"No provider for {model.backend}")
        path = self.store.require(model)
        session = provider.load(model, path, device)
        try:
            yield session
        finally:
            session.close()
