import logging
from collections.abc import Iterator
from importlib import import_module
from pathlib import Path

import numpy as np

from ..registry import ModelUnavailable
from ..speech import Segment, Word


class FasterWhisper:
    def __init__(self, path: Path):
        for name in ("model.bin", "tokenizer.json", "config.json"):
            if not (path / name).is_file():
                raise ModelUnavailable(f"Missing local speech model file: {name}")
        try:
            backend = import_module("faster_whisper")
        except ImportError as exc:
            raise ModelUnavailable(
                "Install framescope[speech] to use local transcription"
            ) from exc
        self.model = "faster-whisper/" + path.resolve().name
        self._factory = backend.WhisperModel
        self._path = str(path.resolve())
        self.device = "cpu"
        try:
            if import_module("ctranslate2").get_cuda_device_count():
                from ..acceleration import preload
                from .onnx import _ort

                try:
                    preload(_ort())
                except ModelUnavailable:
                    pass
                self.session = self._open("cuda")
                self.device = "cuda"
                return
        except (RuntimeError, OSError, ValueError) as exc:
            logging.getLogger(__name__).warning("Whisper using CPU: %s", exc)
        self.session = self._open("cpu")

    def _open(self, device: str):
        return self._factory(
            self._path,
            device=device,
            compute_type="int8_float16" if device == "cuda" else "int8",
            local_files_only=True,
        )

    def transcribe(self, mono16: np.ndarray, language: str | None) -> Iterator[Segment]:
        emitted = False
        try:
            for segment in self._segments(mono16, language):
                emitted = True
                yield segment
        except (RuntimeError, OSError) as exc:
            if self.device != "cuda" or emitted:
                raise
            logging.getLogger(__name__).warning("Retrying Whisper on CPU: %s", exc)
            self.session = self._open("cpu")
            self.device = "cpu"
            yield from self._segments(mono16, language)

    def _segments(self, mono16: np.ndarray, language: str | None) -> Iterator[Segment]:
        segments, info = self.session.transcribe(
            mono16,
            language=language,
            word_timestamps=True,
            vad_filter=True,
            condition_on_previous_text=False,
            beam_size=5,
        )
        for s in segments:
            yield Segment(
                s.start,
                s.end,
                s.text.strip(),
                info.language,
                tuple(Word(w.start, w.end, w.word, w.probability) for w in s.words or ()),
            )
