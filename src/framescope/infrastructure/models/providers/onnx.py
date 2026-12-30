from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from ..acceleration import preload, run_onnx
from ..registry import Manifest, ModelUnavailable
from ..runtime import Device


def _ort():
    try:
        return import_module("onnxruntime")
    except (ImportError, OSError) as exc:
        raise ModelUnavailable(
            "ONNX Runtime unavailable. Install framescope[onnx] or framescope[cuda]"
        ) from exc


class OnnxSession:
    def __init__(self, session: Any, *, auto: bool = False):
        self._auto = auto
        self._session = session
        self.device = "cuda" if "CUDAExecutionProvider" in session.get_providers() else "cpu"
        self.inputs = tuple(node.name for node in session.get_inputs())
        self.outputs = tuple(node.name for node in session.get_outputs())

    def run(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self._session is None:
            raise RuntimeError("Session closed")
        if set(inputs) != set(self.inputs):
            raise ValueError(f"Expected inputs {self.inputs}, received {tuple(inputs)}")
        try:
            values = run_onnx(self._session, list(self.outputs), dict(inputs), auto=self._auto)
            if (
                self.device == "cuda"
                and "CUDAExecutionProvider" not in self._session.get_providers()
            ):
                self.device = "cpu"
        except Exception as exc:
            raise ValueError(f"ONNX inference failed: {exc}") from exc
        return dict(zip(self.outputs, values, strict=True))

    def close(self) -> None:
        self._session = None


class OnnxProvider:
    def devices(self) -> tuple[str, ...]:
        available = _ort().get_available_providers()
        return tuple(
            device
            for device, provider in (
                ("cpu", "CPUExecutionProvider"),
                ("cuda", "CUDAExecutionProvider"),
            )
            if provider in available
        )

    def load(self, manifest: Manifest, path: Path, device: Device) -> OnnxSession:
        devices = self.devices()
        if device != "auto" and device not in devices:
            raise ModelUnavailable(
                f"{device} provider unavailable. Available providers: {devices}"
            )
        candidates = [d for d in ("cuda", "cpu") if d in devices and device in ("auto", d)]
        error = None
        for candidate in candidates:
            name = "CUDAExecutionProvider" if candidate == "cuda" else "CPUExecutionProvider"
            try:
                if candidate == "cuda":
                    preload(_ort())
                raw = _ort().InferenceSession(str(path), providers=[name])
                session = OnnxSession(raw, auto=device == "auto")
                if session.device != candidate and device != "auto":
                    session.close()
                    raise ModelUnavailable(f"Requested {candidate} could not be activated")
                raw.disable_fallback()
                return session
            except Exception as exc:  # noqa: BLE001 - ORT native exception classes vary by provider
                error = exc
        raise ModelUnavailable(
            f"Cannot load {manifest.key} on {device}: {error or 'no provider'}"
        ) from error
