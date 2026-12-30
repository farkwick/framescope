from collections.abc import Iterator
from functools import lru_cache
from math import log2
from struct import Struct

import cv2
import numpy as np
from pydantic import JsonValue

from framescope.analyzers.video.shots.detector import ShotSpans
from framescope.core import Finding, TimeSpan
from framescope.pipeline import Image


@lru_cache(maxsize=8)
def _sample_grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """A stable, jittered sample in each cell avoids averaging opposite hues."""
    cols, rows = (128, 96) if width >= height else (96, 128)
    cols, rows = min(cols, width), min(rows, height)
    rng = np.random.default_rng(2026)
    y = (np.arange(rows)[:, None] + rng.random((rows, cols))) * (height / rows)
    x = (np.arange(cols)[None, :] + rng.random((rows, cols))) * (width / cols)
    return y.astype(np.intp), x.astype(np.intp)


def distribution(rgb: np.ndarray) -> np.ndarray:
    # Twelve hue sectors centered on red, orange, yellow, ... plus three neutrals.
    h, w = rgb.shape[:2]
    small = rgb if h * w <= 16384 else rgb[_sample_grid(h, w)]
    hue, sat, val = cv2.split(cv2.cvtColor(small, cv2.COLOR_RGB2HSV))
    labels = (hue + 7) // 15 % 12
    labels[sat < 32] = 13
    labels[(sat < 32) & (val > 215)] = 14
    labels[val < 32] = 12
    sums = np.zeros((15, 4))
    bins = labels.ravel().astype(np.intp)
    sums[:, 0] = np.bincount(bins, minlength=15)
    for c in range(3):
        sums[:, c + 1] = np.bincount(bins, weights=small[:, :, c].ravel(), minlength=15)
    return sums / labels.size


def describe(values: np.ndarray, change: float | None) -> dict[str, JsonValue]:
    weights = values[:, 0]
    ranks = np.argsort(-weights, kind="stable")
    palette: list[JsonValue] = []
    for i in ranks[:5]:
        if weights[i] < 0.01:
            break
        rgb = np.rint(values[i, 1:] / weights[i]).clip(0, 255).astype(int)
        palette.append(
            {"hex": "#{:02X}{:02X}{:02X}".format(*tuple(rgb)), "fraction": float(weights[i])}
        )
    active = weights[weights > 0]
    hues = sorted((i for i in range(12) if weights[i] >= 0.08), key=lambda i: -weights[i])
    separation = None
    if len(hues) >= 2:
        gap = abs(hues[0] - hues[1])
        separation = min(gap, 12 - gap) * 30
    colors = values[weights > 0, 1:] / active[:, None] / 255
    spread = np.sqrt(active @ ((colors - active @ colors) ** 2).mean(axis=1))
    return {
        "rgb_contrast": float(spread),
        "chromatic_fraction": float(np.clip(weights[:12].sum(), 0, 1)),
        "neutral_fraction": float(np.clip(weights[12:].sum(), 0, 1)),
        "palette": palette,
        "diversity": float(-np.sum(active * np.log2(active)) / log2(15)),
        "warm_balance": float(weights[:12] @ np.cos(np.deg2rad(np.arange(12) * 30 - 30))),
        "hue_separation_deg": separation,
        "mean_adjacent_change": change,
    }


_TIME = Struct("=qq")
_RECORD = _TIME.size + 15 * 4 * np.dtype(np.float32).itemsize


class Color:
    def __init__(self, *, per_frame: bool = False):
        self.shots = ShotSpans()
        self.frames = bytearray()
        self.per_frame = per_frame

    def bind_shots(self, spans: list[TimeSpan]) -> None:
        self.shots.bind_shots(spans)

    def push(self, image: Image) -> None:
        self.shots.push(image)
        rgb = image.native_rgb if image.native_rgb is not None else image.rgb
        # Retain only fixed-width measurements while offline shot cuts are pending.
        self.frames.extend(_TIME.pack(image.span.start_us, image.span.end_us))
        self.frames.extend(distribution(rgb).astype(np.float32).tobytes())

    def finish(self) -> Iterator[Finding]:
        cursor = 0
        previous_shot = None
        for span in self.shots.finish():
            total = np.zeros((15, 4))
            previous = None
            count = 0
            changes = 0.0
            while cursor < len(self.frames):
                start, end = _TIME.unpack_from(self.frames, cursor)
                if start >= span.end_us:
                    break
                bins = np.frombuffer(
                    self.frames, dtype=np.float32, count=60, offset=cursor + _TIME.size
                ).reshape(15, 4)
                duration = end - start
                total += bins.astype(float) * duration
                diff = None
                if previous is not None:
                    diff = float(np.abs(previous - bins[:, 0]).sum()) / 2
                    changes += diff
                    count += 1
                if self.per_frame:
                    yield Finding(
                        topic="video.color.frame",
                        kind="observation",
                        span=TimeSpan(start_us=start, end_us=end),
                        data=describe(bins, diff),
                    )
                previous = bins[:, 0]
                cursor += _RECORD
            metrics = describe(
                total / (span.end_us - span.start_us), changes / count if count else None
            )
            weights = total[:, 0] / total[:, 0].sum()
            metrics["previous_shot_palette_distance"] = (
                float(np.abs(weights - previous_shot).sum() / 2)
                if previous_shot is not None
                else None
            )
            previous_shot = weights
            yield Finding(topic="video.color", kind="observation", span=span, data=metrics)
            gap = metrics["hue_separation_deg"]
            balance = metrics["warm_balance"]
            assert isinstance(balance, float)
            yield Finding(
                topic="video.color.relationship",
                kind="inference",
                span=span,
                data={
                    "temperature": "warm"
                    if balance > 0.15
                    else "cool"
                    if balance < -0.15
                    else "neutral",
                    "relationship": None
                    if gap is None
                    else "complementary"
                    if gap == 180
                    else "analogous"
                    if gap == 30
                    else "contrasting",
                },
            )
