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
        self.session = backend.WhisperModel(
            str(path.resolve()), device="cpu", compute_type="int8", local_files_only=True
        )

    def transcribe(self, mono16: np.ndarray, language: str | None) -> Iterator[Segment]:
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
