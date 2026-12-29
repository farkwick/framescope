"""Native channel sample measurements and time-localized signal states."""

from collections.abc import Iterator
from math import log10, sqrt

import numpy as np

from framescope.core import Finding, TimeSpan
from framescope.media.audio import Block


def db(amplitude: float) -> float | None:
    return round(20 * log10(amplitude), 3) if amplitude > 0 else None


class Levels:
    def __init__(self, details: bool):
        self.details = details
        self.squares = 0.0
        self.peak = 0.0
        self.count = 0
        self.near = 0
        self.runs: dict[str, TimeSpan] = {}

    def close(self, kind: str) -> Iterator[Finding]:
        span = self.runs.pop(kind, None)
        if span and (kind != "silence" or span.end_us - span.start_us >= 250000):
            yield Finding(
                topic="audio." + kind,
                kind="inference",
                span=span,
                data={"threshold_dbfs": -50 if kind == "silence" else -0.1},
            )

    def push(self, b: Block) -> Iterator[Finding]:
        a = b.samples
        power = np.square(a, dtype=np.float64).mean(axis=0)
        self.squares += float(power.sum()) * a.shape[0]
        self.count += a.size
        peak = float(np.max(np.abs(a)))
        self.peak = max(self.peak, peak)
        threshold = 10 ** (-0.1 / 20)
        self.near += int(np.count_nonzero(np.abs(a) >= threshold))
        hop = max(1, round(b.rate * 0.02))
        starts = np.arange(0, a.shape[1], hop)
        widths = np.diff(np.append(starts, a.shape[1]))
        rms = np.sqrt(np.add.reduceat(power, starts) / widths)
        peaks = np.maximum.reduceat(np.abs(a).max(axis=0), starts)
        for name, flags in (
            ("silence", rms <= 10 ** (-50 / 20)),
            ("near_full_scale", peaks >= threshold),
        ):
            if name in self.runs and self.runs[name].end_us != b.start_us:
                yield from self.close(name)
            for i, flag in enumerate(flags):
                if flag:
                    start = self.runs[name].start_us if name in self.runs else b.time(i * hop)
                    self.runs[name] = TimeSpan(
                        start_us=start, end_us=b.time(min((i + 1) * hop, a.shape[1]))
                    )
                elif name in self.runs:
                    yield from self.close(name)
        if self.details:
            for i in range(0, len(rms), 5):
                start = i * hop
                end = min(start + 5 * hop, a.shape[1])
                yield Finding(
                    topic="audio.energy",
                    kind="observation",
                    span=TimeSpan(start_us=b.time(start), end_us=b.time(end)),
                    data={
                        "rms_dbfs": db(sqrt(float(power[start:end].mean()))),
                        "peak_dbfs": db(float(max(peaks[i : i + 5]))),
                    },
                )

    def finish(self) -> Iterator[Finding]:
        for name in list(self.runs):
            yield from self.close(name)
        yield Finding(
            topic="audio.levels",
            kind="observation",
            data={
                "peak_dbfs": db(self.peak),
                "rms_dbfs": db(sqrt(self.squares / self.count)),
                "near_full_scale_samples": self.near,
                "samples_all_channels": self.count,
            },
        )
