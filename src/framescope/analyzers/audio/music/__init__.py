"""Acoustic sections, independent of song form and the decoder's chunk boundaries."""

import itertools
from collections.abc import Iterator

import numpy as np

from framescope.core import Finding, TimeSpan

from ..levels import db
from ..signal import Frame


def sections(frames: list[Frame]) -> Iterator[Finding]:
    if not frames:
        return
    powers = np.array([f.power for f in frames])
    if powers.max() < 1e-9:
        return
    bands = np.stack([f.bands for f in frames])
    levels = 10 * np.log10(np.maximum(powers, 1e-9))
    # Contrast adjacent 1 s contexts. Reject isolated impulses with robust medians.
    if len(frames) >= 20:
        windows = np.lib.stride_tricks.sliding_window_view(levels, 10)
        mid = np.median(windows, axis=-1)
        smooth = np.cumsum(np.vstack([np.zeros(3), bands]), axis=0)
        color = (smooth[10:] - smooth[:-10]) / 10
        strength = np.abs(mid[10:] - mid[:-10]) / 9 + np.linalg.norm(
            color[10:] - color[:-10], axis=1
        )
        # Break flat maxima at the strongest actual transition.
        delta = np.abs(np.diff(levels)) / 9 + np.linalg.norm(np.diff(bands, axis=0), axis=1)
        scores = strength + 0.01 * np.minimum(delta[9 : len(frames) - 10], 3)
        peaks = np.lib.stride_tricks.sliding_window_view(np.pad(scores, 10), 21).max(axis=1)
        cuts = [0]
        for idx in np.flatnonzero((strength >= 0.95) & (scores >= peaks)):
            n = int(idx) + 10
            if n - cuts[-1] >= 10:
                cuts.append(n)
    else:
        cuts = [0]
    cuts.append(len(frames))
    samples = np.array([f.samples for f in frames])
    energy = [
        float(np.average(powers[i:j], weights=samples[i:j]))
        for i, j in itertools.pairwise(cuts)
    ]
    highest = max(energy)
    for k, (i, j) in enumerate(itertools.pairwise(cuts)):
        peak = i + int(np.argmax(powers[i:j]))
        trend = float(
            np.median(levels[max(i, j - 10) : j]) - np.median(levels[i : min(i + 10, j)])
        )
        yield Finding(
            topic="audio.structure.section",
            kind="inference",
            span=TimeSpan(start_us=frames[i].span.start_us, end_us=frames[j - 1].span.end_us),
            data={
                "rms_dbfs": db(energy[k] ** 0.5),
                "trend": "rise" if trend > 4 else "fall" if trend < -4 else "steady",
                "relative_energy": round(energy[k] / highest, 4),
                "peak_window_start_us": frames[peak].span.start_us if powers[peak] else None,
                "change_db": round(
                    float(10 * np.log10(max(energy[k], 1e-9) / max(energy[k - 1], 1e-9))), 2
                )
                if k
                else None,
            },
        )
