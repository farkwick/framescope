"""Signal quality candidates. Keep inferred noise separate from measured silence."""

from collections.abc import Iterator
from itertools import groupby
from statistics import median

import numpy as np

from framescope.core import Finding, TimeSpan
from framescope.media.audio import Block

from ..levels import db
from ..signal import Frame


def profile_quality(frames: list[Frame]) -> Iterator[Finding]:
    if not frames:
        return
    full = [f for f in frames if f.span.end_us - f.span.start_us >= 90000 and f.power > 1e-12]
    if len(full) >= 10:
        powers = np.array([f.power for f in full])
        low, high = np.quantile(powers, [0.2, 0.9])
        quiet = [f.power for f in full if f.power <= low and f.flatness >= 0.25]
        floor = median(quiet) if len(quiet) >= 3 else None
        snr = None
        if floor and high >= 4 * floor:
            snr = db(float(high / floor - 1) ** 0.5)
        yield Finding(
            topic="audio.noise_profile",
            kind="inference",
            span=TimeSpan(start_us=frames[0].span.start_us, end_us=frames[-1].span.end_us),
            data={
                "active_windows": len(full),
                "reference_windows": len(quiet),
                "noise_floor_dbfs": db(floor**0.5) if floor else None,
                "p90_dbfs": db(float(high) ** 0.5),
                "estimated_snr_db": snr,
            },
        )
    for freq, group in groupby(frames, key=lambda f: f.tone_hz):
        if freq is None:
            continue
        run = list(group)
        if len(run) >= 5:
            yield Finding(
                topic="audio.high_tone",
                kind="inference",
                span=TimeSpan(start_us=run[0].span.start_us, end_us=run[-1].span.end_us),
                data={"frequency_hz": freq, "windows": len(run)},
            )


class Transients:
    """Detect isolated peaks and bounded digital zeros on a 5 ms grid."""

    def __init__(self) -> None:
        self.tail: np.ndarray | None = None
        self.end: int | None = None
        self.times: list[int] = []

    def push(self, b: Block) -> Iterator[Finding]:
        size = b.samples.shape[1]
        grid = np.arange((size * 200 + b.rate - 1) // b.rate, dtype=np.int64)
        starts = np.unique((grid * b.rate) // 200)
        times = [b.time(int(j)) for j in starts]
        peaks = np.maximum.reduceat(np.abs(b.samples), starts, axis=1)
        prefix = 0
        if self.tail is not None and b.start_us == self.end:
            prefix = self.tail.shape[1]
            peaks = np.concatenate([self.tail, peaks], axis=1)
            times = self.times + times
        self.end = b.span.end_us
        self.tail = peaks[:, -22:].copy()
        self.times = times[-22:]
        for channel, x in enumerate(peaks):
            active = x >= 0.01
            # Both neighbours must be much quieter, including at a block edge.
            spikes = (
                np.flatnonzero((x[1:-1] >= 0.25) & (x[1:-1] >= 10 * np.maximum(x[:-2], x[2:])))
                + 1
            )
            for k in spikes[spikes + 1 >= prefix]:
                i = int(k)
                yield Finding(
                    topic="audio.impulse",
                    kind="inference",
                    span=TimeSpan(start_us=times[i], end_us=times[i + 1]),
                    data={"channel": channel, "peak_dbfs": db(float(x[k]))},
                )
            edges = np.flatnonzero(
                np.diff((x == 0).astype(np.int8), prepend=np.int8(0), append=np.int8(0))
            )
            left, right = edges[::2], edges[1::2]
            valid = (
                (left > 0)
                & (right < len(x))
                & (right >= prefix)
                & (right - left >= 2)
                & (right - left <= 20)
            )
            for a, c in zip(left[valid], right[valid], strict=True):
                if active[a - 1] and active[c]:
                    yield Finding(
                        topic="audio.dropout",
                        kind="inference",
                        span=TimeSpan(
                            start_us=times[int(a)],
                            end_us=times[int(c)],
                        ),
                        data={"channel": channel, "zero_windows": int(c - a)},
                    )
