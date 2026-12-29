from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from framescope.core import Finding, TimeSpan


@dataclass(frozen=True)
class Point:
    frame: int
    span: TimeSpan
    center: tuple[float, float]
    room: dict[str, float]
    lead: float | None
    primary: bool
    pattern: tuple[str, ...]
    flags: tuple[str, ...]


def describe(track: int, seq: list[Point]) -> Iterator[Finding]:
    """Each sequence must be continuous, in one shot and one track."""
    first, last = seq[0], seq[-1]
    xy = np.array([p.center for p in seq])
    offset = np.linalg.norm(xy - xy.mean(axis=0), axis=1)
    seconds = (last.span.start_us - first.span.start_us) / 1e6
    shifts = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    lead = [p.lead for p in seq if p.lead is not None]
    yield Finding(
        topic="video.composition.track",
        kind="inference",
        span=TimeSpan(start_us=first.span.start_us, end_us=last.span.end_us),
        data={
            "track_id": track,
            "frames": len(seq),
            "primary_frames": sum(p.primary for p in seq),
            "mean_center": xy.mean(axis=0).tolist(),
            "center_rms": float(np.sqrt((offset**2).mean())) if seconds else None,
            "path_norm_s": float(shifts.sum() / seconds) if seconds else None,
            "room_change": {k: last.room[k] - v for k, v in first.room.items()},
            "min_lead_room": min(lead) if lead else None,
            "entry_candidate": len(seq) > 1
            and min(first.room.values()) == 0
            and min(last.room.values()) > 0,
            "exit_candidate": len(seq) > 1
            and min(first.room.values()) > 0
            and min(last.room.values()) == 0,
            "pattern_changes": sum(
                a.primary and b.primary and a.pattern != b.pattern for a, b in pairwise(seq)
            ),
        },
    )
    for flag in sorted({k for p in seq for k in p.flags}):
        start = None
        for index, p in enumerate(seq):
            if flag in p.flags:
                if start is None:
                    start = index
                if index + 1 < len(seq) and flag in seq[index + 1].flags:
                    continue
                duration = p.span.end_us - seq[start].span.start_us
                if flag != "off_center" or duration >= 500000:
                    yield Finding(
                        topic="video.composition.review",
                        kind="inference",
                        span=TimeSpan(start_us=seq[start].span.start_us, end_us=p.span.end_us),
                        data={
                            "track_id": track,
                            "reason": flag,
                            "first_frame": seq[start].frame,
                            "last_frame": p.frame,
                            "frames": index - start + 1,
                        },
                    )
                start = None


def intervals(track: int, points: list[Point]) -> Iterator[Finding]:
    start = 0
    for i, p in enumerate(points):
        if (
            i + 1 < len(points)
            and points[i + 1].frame == p.frame + 1
            and p.span.end_us == points[i + 1].span.start_us
        ):
            continue
        yield from describe(track, points[start : i + 1])
        start = i + 1
