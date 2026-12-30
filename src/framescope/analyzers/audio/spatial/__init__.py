"""Paired channel balance, phase and mono-fold risk. No inferred 3D coordinates."""

from collections.abc import Iterator

import numpy as np

from framescope.core import Finding, TimeSpan
from framescope.media.audio import Block

from ..levels import db


def spatial(b: Block) -> Iterator[Finding]:
    if len(b.samples) == 2 and (not b.channel_names or b.channel_names == ("NONE", "NONE")):
        yield from _pair(b, 0, 1, "unspecified")
        return
    for left, right in (
        ("FL", "FR"),
        ("SL", "SR"),
        ("BL", "BR"),
        ("FLC", "FRC"),
        ("TFL", "TFR"),
        ("TBL", "TBR"),
    ):
        if left in b.channel_names and right in b.channel_names:
            yield from _pair(
                b, b.channel_names.index(left), b.channel_names.index(right), f"{left}/{right}"
            )


def _pair(b: Block, left: int, right: int, pair: str) -> Iterator[Finding]:
    for start in range(0, b.samples.shape[1], b.rate):
        x, y = b.samples[[left, right], start : start + b.rate].astype(float)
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
            topic="audio.stereo" if len(b.samples) == 2 else "audio.channel_pair",
            kind="observation",
            span=TimeSpan(start_us=b.time(start), end_us=b.time(start + len(x))),
            data={
                "pair": pair,
                "left_index": left,
                "right_index": right,
                "right_minus_left_db": db((r / l) ** 0.5) if l and r else None,
                "negative_correlation": corr < -0.8 if corr is not None else None,
                "left_dbfs": db(l**0.5),
                "right_dbfs": db(r**0.5),
                "power_balance": round((r - l) / (r + l), 4),
                "correlation": corr,
                "side_fraction": round(side / (mid + side), 4),
                "mono_cancellation_risk": side > 9 * mid,
                "weak_channel": "left" if l < r * 0.001 else "right" if r < l * 0.001 else None,
            },
        )
