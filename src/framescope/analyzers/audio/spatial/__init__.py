"""Stereo signal balance, phase and mono-fold risk. No inferred 3D coordinates."""

from collections.abc import Iterator

import numpy as np

from framescope.core import Finding, TimeSpan
from framescope.media.audio import Block

from ..levels import db


def spatial(b: Block) -> Iterator[Finding]:
    if len(b.samples) != 2:
        return
    for start in range(0, b.samples.shape[1], b.rate):
        x, y = b.samples[:, start : start + b.rate].astype(float)
        l, r = float(np.mean(x * x)), float(np.mean(y * y))
        if l + r < 1e-9:
            continue
        mid = float(np.mean(((x + y) / 2) ** 2))
        side = float(np.mean(((x - y) / 2) ** 2))
        x -= x.mean()
        y -= y.mean()
        norm = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
        corr = round(float(np.clip((x * y).sum() / norm, -1, 1)), 4) if norm > 1e-12 else None
        yield Finding(
            topic="audio.stereo",
            kind="observation",
            span=TimeSpan(start_us=b.time(start), end_us=b.time(start + len(x))),
            data={
                "left_dbfs": db(l**0.5),
                "right_dbfs": db(r**0.5),
                "power_balance": round((r - l) / (r + l), 4),
                "correlation": corr,
                "side_fraction": round(side / (mid + side), 4),
                "mono_cancellation_risk": side > 9 * mid,
                "weak_channel": "left" if l < r * 0.001 else "right" if r < l * 0.001 else None,
            },
        )
