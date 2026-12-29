"""Source presentation timestamps, never rebased to the first frame."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction

import av

from framescope.core import TimeSpan


def to_us(ticks: int, base: Fraction) -> int:
    if base <= 0:
        raise ValueError("Invalid time base")
    return round(ticks * base * 1_000_000)


def audio_sample_at(time_us: int, start_us: int, rate_hz: int) -> int:
    """Signed sample offset, rounded to the nearest sample."""
    if rate_hz <= 0:
        raise ValueError("Invalid sample rate")
    return round(Fraction((time_us - start_us) * rate_hz, 1_000_000))


@dataclass(frozen=True)
class TimedFrame:
    frame: av.VideoFrame
    span: TimeSpan
    estimated_end: bool = False

    @property
    def dts_us(self) -> int | None:
        """Decoder-provided DTS, when available. Presentation order always uses PTS."""
        base = self.frame.time_base
        if self.frame.dts is None or not base:
            return None
        return to_us(self.frame.dts, Fraction(base.numerator, base.denominator))


def timeline(frames: Iterable[av.VideoFrame]) -> Iterator[TimedFrame]:
    previous = None
    start = 0
    last_delta = None
    for frame in frames:
        if frame.pts is None or not frame.time_base:
            raise ValueError("Missing presentation timestamp or time base")
        current = to_us(
            frame.pts, Fraction(frame.time_base.numerator, frame.time_base.denominator)
        )
        if previous is not None:
            if current <= start:
                raise ValueError("Non-increasing presentation timestamps")
            yield TimedFrame(previous, TimeSpan(start_us=start, end_us=current))
            last_delta = current - start
        previous, start = frame, current
    if previous is None:
        return
    if (
        previous.duration
        and previous.duration > 0
        and previous.time_base
        and previous.pts is not None
    ):
        end = to_us(
            previous.pts + previous.duration,
            Fraction(previous.time_base.numerator, previous.time_base.denominator),
        )
        estimated = False
    elif last_delta is not None:
        end, estimated = start + last_delta, True
    else:
        raise ValueError("Unknown duration for isolated frame")
    yield TimedFrame(previous, TimeSpan(start_us=start, end_us=end), estimated)
