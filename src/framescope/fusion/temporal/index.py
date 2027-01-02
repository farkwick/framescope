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


REVIEW_TOPICS = (
    "video.color",
    "video.quality.risk",
    "video.motion.interval",
    "video.tracking.track",
    "video.tracking.gap",
    "video.action.interval",
    "video.semantics.frame",
    "video.semantics.window",
    "video.semantics.detail",
    "video.semantics.review",
    "audio.gap",
    "audio.silence",
    "audio.speech.segment",
)

TOPICS = {
    *REVIEW_TOPICS,
    "video.shot",
    "video.action.phase",
    "video.action.moment",
    "audio.speech.word",
    "audio.timeline",
    "video.timeline",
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
