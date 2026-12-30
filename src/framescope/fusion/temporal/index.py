"""Half-open source-time queries with stable pointers into the original report."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import accumulate

from pydantic import JsonValue

from framescope.core import Report, TimeSpan


@dataclass(frozen=True)
class Row:
    ref: str
    topic: str
    span: TimeSpan
    data: dict[str, JsonValue]

    @property
    def track(self) -> int | None:
        track = self.data.get("track_id")
        return track if isinstance(track, int) else None

    def inside(self, span: TimeSpan) -> bool:
        return span.start_us <= self.span.start_us and self.span.end_us <= span.end_us


class Series:
    def __init__(self, rows: list[Row]):
        self.rows = sorted(rows, key=lambda r: r.span.start_us)
        self.starts = [r.span.start_us for r in self.rows]
        self.ends = list(accumulate((r.span.end_us for r in self.rows), max))

    def overlap(self, span: TimeSpan) -> Iterator[Row]:
        lo = bisect_right(self.ends, span.start_us)
        hi = bisect_left(self.starts, span.end_us)
        for i in range(lo, hi):
            row = self.rows[i]
            if row.span.end_us > span.start_us:
                yield row


AUDIO_CONTEXT = (
    "audio.semantic.source",
    "audio.semantic.event",
    "audio.semantic.music_affect",
    "audio.semantic.vocal_delivery",
    "audio.semantic.instrument",
    "audio.semantic.genre",
    "audio.structure.section",
    "audio.dialogue.turn",
)

REVIEW_TOPICS = (
    "video.color",
    "video.signal.sample",
    "video.quality.risk",
    "video.lighting.flicker",
    "video.camera_motion.segment",
    "video.camera_motion.stability",
    "video.camera_motion.subject",
    "audio.dialogue.balance",
    "audio.impulse",
    "audio.dropout",
    "audio.high_tone",
    "audio.gap",
    "audio.silence",
    "audio.clipping.longest",
    "audio.speech.segment",
)

TOPICS = {
    *REVIEW_TOPICS,
    *AUDIO_CONTEXT,
    "video.shot",
    "video.tracking.track",
    "video.tracking.gap",
    "video.motion.interval",
    "video.action.interval",
    "video.action.phase",
    "video.action.moment",
    "video.shot_scale.frame",
    "video.camera_motion.step",
    "video.semantics.frame",
    "video.semantics.window",
    "video.semantics.detail",
    "video.semantics.review",
    "audio.speech.segment",
    "audio.speech.word",
    "audio.onset",
    "audio.beat",
    "audio.timeline",
    "video.timeline",
    "audio.gap",
    "audio.silence",
}


class Index:
    def __init__(self, report: Report):
        by_topic: dict[str, list[Row]] = defaultdict(list)
        for analysis in report.analyses:
            for n, f in enumerate(analysis.findings):
                if f.span and f.topic in TOPICS:
                    by_topic[f.topic].append(
                        Row(f"{analysis.analyzer}#{n}", f.topic, f.span, f.data)
                    )
        self.series = {key: Series(by_topic[key]) for key in TOPICS}
        self.shots = {r.ref: i for i, r in enumerate(self["video.shot"].rows, 1)}
        self.tracks = {
            r.track: r for r in self["video.tracking.track"].rows if r.track is not None
        }

    def __getitem__(self, topic: str) -> Series:
        return self.series[topic]
