"""Replaceable local transcription interface. All offsets are relative to the input."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str
    probability: float | None = None


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str
    language: str
    words: tuple[Word, ...] = ()


class SpeechSession(Protocol):
    @property
    def model(self) -> str: ...
    def transcribe(self, mono16: np.ndarray, language: str | None) -> Iterable[Segment]: ...
