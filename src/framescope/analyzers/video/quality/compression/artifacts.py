"""Compression artifact proxies. Measure the native pixel lattice before resizing."""

import numpy as np


def _axis(gray: np.ndarray) -> tuple[float, float, float]:
    if gray.shape[1] < 24:
        return 0.0, 0.0, 0.0
    d = np.diff(gray.astype(np.int16), axis=1)
    a = np.abs(d)
    # Ignore high-contrast object edges. Compare 8-pixel boundaries with other phases.
    levels = np.where(a <= 48, a, 0).mean(axis=0)
    block = float(levels[7::8].mean() - levels[np.arange(len(levels)) % 8 != 7].mean())
    # Small opposing overshoots on both sides of a large step.
    step = d[:, 2:-2].astype(np.int32)
    edges = np.abs(step) >= 60
    halo = (
        (step * d[:, 1:-3] < 0)
        & (step * d[:, 3:-1] < 0)
        & (a[:, 1:-3] >= 4)
        & (a[:, 3:-1] >= 4)
        & (a[:, 1:-3] < 32)
        & (a[:, 3:-1] < 32)
    )
    ringing = (
        float((edges & halo).sum() / max(1, int(edges.sum()))) if edges.sum() >= 8 else 0.0
    )
    # Repeated, same-sign small steps separated by flat plateaus.
    steps = (a >= 3) & (a <= 16)
    positive = (steps & (d > 0)).sum(axis=1)
    negative = (steps & (d < 0)).sum(axis=1)
    ramp = (
        (np.maximum(positive, negative) >= 4)
        & (np.minimum(positive, negative) <= 1)
        & ((a == 0).mean(axis=1) > 0.65)
        & (a.max(axis=1) <= 16)
    )
    return max(0.0, block), ringing, float(ramp.mean())


def artifacts(gray: np.ndarray) -> dict[str, float]:
    # Limit scanlines without changing spacing along the tested axis.
    scores = [_axis(view[:: max(1, (len(view) + 255) // 256)]) for view in (gray, gray.T)]
    return dict(
        zip(
            ("block_excess", "ringing_fraction", "banding_fraction"),
            map(max, zip(*scores)),
            strict=True,
        )
    )
