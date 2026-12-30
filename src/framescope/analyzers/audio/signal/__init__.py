"""100 ms native-rate spectral summaries shared by music and signal analysis."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from framescope.core import Finding, TimeSpan
from framescope.media.audio import Block

from ..levels import db


@dataclass(frozen=True)
class Frame:
    span: TimeSpan
    power: float
    centroid: float
    bands: np.ndarray
    samples: int
    flatness: float = 0.0
    tone_hz: float | None = None


def features(b: Block) -> Iterator[Frame]:
    n = max(4, round(0.1 * b.rate))
    window = np.hanning(n)
    hz = np.fft.rfftfreq(n, 1 / b.rate)
    bins = np.searchsorted([250.0, 2000.0], hz, side="right")
    for i in range(0, b.samples.shape[1], n):
        chunk = b.samples[:, i : i + n]
        size = chunk.shape[1]
        taper = window if size == n else np.hanning(size) if size >= 4 else np.ones(size)
        power = float(np.mean(np.square(chunk, dtype=float)))
        spec = np.mean(abs(np.fft.rfft(chunk * taper, n=n, axis=1)) ** 2, axis=0)
        total = float(spec.sum())
        if total:
            spec /= total
        flatness = 0.0
        tone = None
        if total and size == n:
            ac = spec[1:]
            mean = float(ac.mean())
            if mean > 0:
                flatness = float(np.exp(np.log(np.maximum(ac, 1e-30)).mean()) / mean)
            peak = int(spec.argmax())
            if power >= 1e-6 and hz[peak] >= 4000 and spec[peak - 1 : peak + 2].sum() >= 0.65:
                tone = round(float(hz[peak]), 1)
        yield Frame(
            TimeSpan(start_us=b.time(i), end_us=b.time(i + size)),
            power,
            float(spec @ hz),
            np.bincount(bins, weights=spec, minlength=3),
            size,
            flatness,
            tone,
        )


def spectrum(frames: list[Frame]) -> Finding:
    weights = np.array([f.power * f.samples for f in frames])
    bands = weights @ np.stack([f.bands for f in frames])
    total = float(weights.sum())
    peak = frames[int(np.argmax([f.power for f in frames]))]
    return Finding(
        topic="audio.spectrum",
        kind="observation",
        span=TimeSpan(start_us=frames[0].span.start_us, end_us=frames[-1].span.end_us),
        data={
            "power_centroid_hz": round(float(weights @ [f.centroid for f in frames]) / total, 2)
            if total
            else None,
            "band_edges_hz": [250, 2000],
            "energy_fractions": (bands / total).round(5).tolist() if total else None,
            "peak_window_start_us": peak.span.start_us if total else None,
            "peak_rms_dbfs": db(peak.power**0.5),
        },
    )
