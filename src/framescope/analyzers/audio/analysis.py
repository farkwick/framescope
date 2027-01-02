from collections.abc import Iterator
from pathlib import Path

from framescope.core import Finding, TimeSpan
from framescope.infrastructure.models.speech import SpeechSession
from framescope.media.audio import AudioReader

from .levels import Levels
from .speech import transcribe


class AudioAnalysis:
    name = "audio.analysis"
    version = "6"

    def __init__(
        self,
        *,
        stream_index: int | None = None,
        details: bool = False,
        speech: SpeechSession | None = None,
        language: str | None = None,
    ):
        if language and speech is None:
            raise ValueError("Language requires a speech session")
        self.stream_index = stream_index
        self.details = details
        self.speech = speech
        self.language = language

    def analyze(self, source: Path) -> Iterator[Finding]:
        levels = Levels(self.details)
        start = end = None
        stream = rate = channels = count = 0
        names: tuple[str, ...] = ()
        gap_us = 0
        for b in AudioReader(source, self.stream_index).blocks():
            if start is None:
                start = b.start_us
            if end is not None and b.start_us > end:
                gap_us += b.start_us - end
                yield Finding(
                    topic="audio.gap",
                    kind="observation",
                    span=TimeSpan(start_us=end, end_us=b.start_us),
                    data={"duration_us": b.start_us - end, "stream_index": b.stream},
                )
            end = b.span.end_us
            names = b.channel_names
            stream, rate, channels = b.stream, b.rate, b.samples.shape[0]
            count += b.samples.shape[1]
            yield from levels.push(b)
            if self.speech:
                yield from transcribe(b, self.speech, self.language)
        assert start is not None and end is not None
        yield from levels.finish()
        yield Finding(
            topic="audio.timeline",
            kind="observation",
            span=TimeSpan(start_us=start, end_us=end),
            data={
                "stream_index": stream,
                "sample_rate": rate,
                "channels": channels,
                "channel_names": [*names],
                "layout_known": bool(names) and all(n not in ("NONE", "UNK") for n in names),
                "gap_us": gap_us,
                "decoded_us": round(count * 1e6 / rate),
                "samples_per_channel": count,
                "speech_model": self.speech.model if self.speech else None,
            },
        )
