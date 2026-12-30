from collections.abc import Iterator
from pathlib import Path

from framescope.core import Finding, TimeSpan
from framescope.infrastructure.models.acoustic import AudioMatcher
from framescope.infrastructure.models.speaker import Embedder
from framescope.infrastructure.models.speech import SpeechSession
from framescope.infrastructure.models.stems import Separator
from framescope.media.audio import AudioReader

from .dialogue import Turns
from .events import classify
from .levels import Levels
from .music import sections
from .quality import loudness
from .quality.profile import Transients, profile_quality
from .rhythm import Rhythm
from .separation import analyze_stems
from .signal import Frame, features, spectrum
from .spatial import spatial
from .speech import transcribe


class AudioAnalysis:
    name = "audio.analysis"
    version = "5"

    def __init__(
        self,
        *,
        stream_index: int | None = None,
        details: bool = False,
        beats: bool = False,
        profile: bool = False,
        meter: bool = False,
        separator: Separator | None = None,
        stems_dir: Path | None = None,
        matcher: AudioMatcher | None = None,
        speaker: Embedder | None = None,
        speech: SpeechSession | None = None,
        language: str | None = None,
    ):
        if language and speech is None:
            raise ValueError("Language requires a speech session")
        self.stream_index = stream_index
        self.details = details
        self.beats = beats or profile
        self.profile = profile
        self.meter = meter
        if stems_dir and not separator:
            raise ValueError("Missing separation model")
        self.separator = separator
        self.stems_dir = stems_dir
        self.matcher = matcher
        if speaker and not speech:
            raise ValueError("--speaker-model requires --speech-model")
        self.speaker = speaker
        self.speech = speech
        self.language = language

    def analyze(self, source: Path) -> Iterator[Finding]:
        levels = Levels(self.details)
        rhythm = Rhythm()
        transients = Transients()
        turns = Turns(self.speaker) if self.speaker else None
        contour: list[Frame] = []
        start = end = None
        stream = rate = channels = count = 0
        names: tuple[str, ...] = ()
        gap_us = 0
        for b in AudioReader(source, self.stream_index).blocks():
            if start is None:
                start = b.start_us
            if end is not None and b.start_us > end:
                gap_us += b.start_us - end
                yield from sections(contour)
                yield from profile_quality(contour)
                contour.clear()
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
            if self.profile:
                frames = list(features(b))
                yield spectrum(frames)
                yield from transients.push(b)
                yield from spatial(b)
                contour.extend(frames)
            if self.beats:
                yield from rhythm.push(b)
            if self.separator:
                yield from analyze_stems(b, self.separator, self.stems_dir)
            if self.matcher:
                yield from classify(b, self.matcher)
            if self.speech:
                items = list(transcribe(b, self.speech, self.language))
                yield from items
                if turns:
                    yield from turns.analyze(b, items)
        assert start is not None and end is not None
        yield from levels.finish()
        yield from sections(contour)
        yield from profile_quality(contour)
        if self.meter:
            yield loudness(
                source,
                stream,
                TimeSpan(start_us=start, end_us=end),
                decoded_seconds=count / rate,
            )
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
                "rhythm_enabled": self.beats,
                "profile_enabled": self.profile,
                "loudness_enabled": self.meter,
                "semantic_model": self.matcher.model if self.matcher else None,
                "speaker_model": self.speaker.model if self.speaker else None,
                "separation_model": self.separator.model if self.separator else None,
                "speech_model": self.speech.model if self.speech else None,
            },
        )
