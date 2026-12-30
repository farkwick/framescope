from types import SimpleNamespace

import numpy as np
import pytest

from framescope.infrastructure.models.acceleration import automatic_session, prefer_cuda
from framescope.infrastructure.models.providers.whisper import FasterWhisper
from framescope.infrastructure.models.speech import Segment


@pytest.mark.parametrize("available,fail", [(True, False), (True, True), (False, False)])
def test_auto_provider(available, fail):
    calls = []
    cpu, cuda = "CPUExecutionProvider", "CUDAExecutionProvider"

    def session(path, options, providers):
        calls.append(providers)
        if fail and cuda in providers:
            raise RuntimeError("GPU unavailable")
        return SimpleNamespace(get_providers=lambda: providers)

    ort = SimpleNamespace(
        InferenceSession=session,
        get_available_providers=lambda: [cpu, cuda] if available else [cpu],
    )
    result = automatic_session(ort, "test.onnx", None)
    assert calls[0] == ([cuda, cpu] if available else [cpu])
    assert result.get_providers()[0] == (cuda if available and not fail else cpu)


def test_torch_load_fallback():
    calls = []

    def move(device):
        calls.append(device)
        if device == "cuda":
            raise RuntimeError("GPU unavailable")

    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    assert prefer_cuda(torch, SimpleNamespace(to=move)) == "cpu"
    assert calls == ["cuda", "cpu"]


@pytest.mark.parametrize("emitted", [True, False])
def test_whisper_retry_only_before_first_segment(emitted):
    class Fake(FasterWhisper):
        def __init__(self):
            self.device = "cuda"

        def _open(self, device):
            return device

        def _segments(self, mono16, language):
            if self.device == "cuda":
                if emitted:
                    yield Segment(0, 1, "first", "en")
                raise RuntimeError("out of memory")
            yield Segment(0, 1, "cpu", "en")

    result = Fake().transcribe(np.zeros(4), None)
    if emitted:
        assert next(result).text == "first"
        with pytest.raises(RuntimeError):
            next(result)
    else:
        assert list(result) == [Segment(0, 1, "cpu", "en")]


def test_cuda_first_kernel_failure():
    from framescope.infrastructure.models.acceleration import run_onnx

    providers = ["CUDAExecutionProvider"]

    def run(outputs, inputs):
        if "CUDAExecutionProvider" in providers:
            raise RuntimeError("cuDNN could not load engine")
        return ["retried"]

    session = SimpleNamespace(
        get_providers=lambda: providers,
        set_providers=lambda names: providers.__setitem__(slice(None), names),
        run=run,
    )
    with pytest.raises(RuntimeError, match="cuDNN"):
        run_onnx(session, [], {}, auto=False)
    assert run_onnx(session, [], {}) == ["retried"]
    assert providers == ["CPUExecutionProvider"]


def test_whisper_driver_error_uses_cpu(tmp_path, monkeypatch):
    from framescope.infrastructure.models.providers import whisper

    for name in ("model.bin", "tokenizer.json", "config.json"):
        (tmp_path / name).touch()

    def detect():
        raise RuntimeError("CUDA driver unavailable")

    backend = SimpleNamespace(
        get_cuda_device_count=detect,
        WhisperModel=lambda path, **kwargs: kwargs,
    )
    monkeypatch.setattr(whisper, "import_module", lambda name: backend)
    model = FasterWhisper(tmp_path)
    assert model.device == "cpu"
    assert model.session["device"] == "cpu"
