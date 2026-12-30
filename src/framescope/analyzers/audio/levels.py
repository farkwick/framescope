"""Native channel sample measurements and time-localized signal states."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import log10, sqrt

import numpy as np
from pydantic import JsonValue

from framescope.core import Finding, TimeSpan
from framescope.media.audio import Block


def db(amplitude: float) -> float | None:
    return round(20 * log10(amplitude), 3) if amplitude > 0 else None


@dataclass
class _Channel:
    count: int = 0
    total: float = 0.0
    squares: float = 0.0
    peak: float = 0.0
    peak_us: int | None = None
    near: int = 0

    def describe(self, index: int) -> JsonValue:
        rms = sqrt(self.squares / self.count)
        return {
            "index": index,
            "peak_dbfs": db(self.peak),
            "peak_us": self.peak_us,
            "rms_dbfs": db(rms),
            "crest_factor_db": db(self.peak / rms) if rms else None,
            "dc_offset": self.total / self.count,
            "near_full_scale_samples": self.near,
        }


class Levels:
    def __init__(self, details: bool):
        self.details = details
        self.channels: list[_Channel] = []
        self.count = 0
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
        if not self.channels:
            self.channels = [_Channel() for _ in a]
        if len(self.channels) != len(a):
            raise ValueError("Audio channel count changed")
        squared = np.square(a, dtype=np.float64)
        power = squared.mean(axis=0)
        self.count += a.size
        absolute = np.abs(a)
        threshold = 10 ** (-0.1 / 20)
        for i, channel in enumerate(self.channels):
            peak_index = int(absolute[i].argmax())
            peak = float(absolute[i, peak_index])
            if peak > channel.peak:
                channel.peak = peak
                channel.peak_us = b.time(peak_index)
            channel.count += a.shape[1]
            channel.total += float(a[i].sum(dtype=np.float64))
            channel.squares += float(squared[i].sum())
            channel.near += int(np.count_nonzero(absolute[i] >= threshold))
        del squared
        hop = max(1, round(b.rate * 0.02))
        starts = np.arange(0, a.shape[1], hop)
        widths = np.diff(np.append(starts, a.shape[1]))
        rms = np.sqrt(np.add.reduceat(power, starts) / widths)
        peaks = np.maximum.reduceat(absolute.max(axis=0), starts)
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
                "peak_dbfs": db(max(c.peak for c in self.channels)),
                "rms_dbfs": db(sqrt(sum(c.squares for c in self.channels) / self.count)),
                "near_full_scale_samples": sum(c.near for c in self.channels),
                "channels": [c.describe(i) for i, c in enumerate(self.channels)],
                "samples_all_channels": self.count,
            },
        )
