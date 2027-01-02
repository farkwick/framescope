"""Bounded, presentation-time sampling after shot boundaries are finalized."""

from collections.abc import Iterator
from dataclasses import dataclass

import cv2

from framescope.core import TimeSpan
from framescope.media import TimedFrame, VideoReader
from framescope.media.timeline import timeline


@dataclass(frozen=True)
class Sample:
    index: int
    span: TimeSpan
    jpeg: bytes
    reason: str


def windows(
    reader: VideoReader,
    shots: list[TimeSpan],
    peaks: dict[int, float],
    limit_us: int,
    targets: dict[int, str] | None = None,
    *,
    max_side: int = 448,
) -> Iterator[tuple[int, list[Sample]]]:
    shot = 0
    start = None
    candidates: dict[int, Sample] = {}
    best = 0.0
    kept: dict[int, TimedFrame] = {}
    other_peak = 0.0

    def flush() -> list[Sample]:
        result = {}
        for k in (1, 0, 2, *[j for j in candidates if j >= 3], -1):
            if k not in candidates:
                continue
            if k == -1 and (
                len(result) >= 7
                or abs(candidates[k].span.start_us - candidates[1].span.start_us) < 250000
            ):
                continue
            sample = candidates[k]
            if sample.index in result:
                continue
            f = kept[k].frame
            scale = min(1, max_side / max(f.width, f.height))
            rgb = f.reformat(
                width=max(1, round(f.width * scale)),
                height=max(1, round(f.height * scale)),
                format="bgr24",
            ).to_ndarray()
            ok, jpeg = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise RuntimeError("Failed to encode keyframe")
            result[sample.index] = Sample(
                sample.index, sample.span, jpeg.tobytes(), sample.reason
            )
        return sorted(result.values(), key=lambda x: x.index)

    for i, frame in enumerate(timeline(reader.frames())):
        ts = frame.span.start_us
        if shot >= len(shots) or ts < shots[shot].start_us:
            raise ValueError("Expected matching shot timestamps")
        if ts >= shots[shot].end_us or (start is not None and ts - start >= limit_us):
            yield shot + 1, flush()
            candidates.clear()
            kept.clear()
            start = None
            best = 0.0
            other_peak = 0.0
            if ts >= shots[shot].end_us:
                shot += 1
                if shot >= len(shots) or ts != shots[shot].start_us:
                    raise ValueError("Shot boundary does not match a source frame")
        if start is None:
            start = ts
        duration = min(limit_us, shots[shot].end_us - start)
        pos = (ts - start) / duration
        # Preserve endpoints and a representative interior frame. A measured
        # peak takes priority over the midpoint only in the interior.
        speed = peaks.get(ts, 0.0) if 0.2 <= pos <= 0.8 else 0.0
        score = (
            1 + speed if speed > 0 else 1 - abs(2 * (ts - start) - duration) / (2 * duration)
        )
        chosen = []
        if not candidates:
            chosen.append((0, "start"))
        if speed > 0 and best > 1:
            if score > best:
                other_peak = best
                candidates[-1] = Sample(
                    candidates[1].index, candidates[1].span, b"", "secondary_peak"
                )
                kept[-1] = kept[1]
            elif score > other_peak:
                chosen.append((-1, "secondary_peak"))
                other_peak = score
        if score > best:
            chosen.append((1, "motion_peak" if speed else "middle"))
            best = score
        chosen.append((2, "end"))
        if targets and ts in targets:
            chosen.append((3 + i, targets[ts]))
        # Only encode retained frames when the window closes.
        for slot, reason in chosen:
            candidates[slot] = Sample(i, frame.span, b"", reason)
            kept[slot] = frame
    if candidates:
        yield shot + 1, flush()
