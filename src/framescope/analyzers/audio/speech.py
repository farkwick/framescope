from collections.abc import Iterator

from framescope.core import Finding, TimeSpan
from framescope.infrastructure.models.speech import SpeechSession
from framescope.media.audio import Block


def transcribe(b: Block, session: SpeechSession, language: str | None) -> Iterator[Finding]:
    def absolute(start: float, end: float) -> TimeSpan | None:
        left = b.start_us + round(start * 1e6)
        right = b.start_us + round(end * 1e6)
        if min(right, b.span.end_us) <= max(left, b.start_us):
            return None
        return TimeSpan(start_us=max(left, b.start_us), end_us=min(right, b.span.end_us))

    samples = b.mono16()
    if len(samples) < 1600 or not samples.any():
        return
    for segment in session.transcribe(samples, language):
        span = absolute(segment.start, segment.end)
        if not segment.text.strip() or not span:
            continue
        yield Finding(
            topic="audio.speech.segment",
            kind="inference",
            span=span,
            data={"model": session.model, "language": segment.language, "text": segment.text},
        )
        for word in segment.words:
            ts = absolute(max(segment.start, word.start), min(segment.end, word.end))
            if not ts or not word.text.strip():
                continue
            yield Finding(
                topic="audio.speech.word",
                kind="inference",
                span=ts,
                data={
                    "text": word.text,
                    "probability": word.probability,
                    "segment_start_us": span.start_us,
                },
            )
