from collections import deque
from collections.abc import Iterator
from math import hypot
from statistics import median

import cv2
import numpy as np

from framescope.analyzers.video.camera.geometry import shared_estimate
from framescope.analyzers.video.lighting.exposure import Flicker
from framescope.core import Finding, TimeSpan
from framescope.pipeline import Image


def risk(key: str, span: TimeSpan, metric: str, value: float, threshold: float) -> Finding:
    return Finding(
        topic="video.quality.risk",
        kind="inference",
        span=span,
        data={
            "type": key,
            "metric": metric,
            "value": value,
            "threshold": threshold,
            "region": "frame",
        },
    )


class Continuity:
    def __init__(self, freeze_us: int = 500000):
        self.freeze_us = freeze_us
        self.duplicate = False
        self.previous: Image | None = None
        self.intervals: deque[int] = deque(maxlen=15)
        self.events: list[Finding] = []
        self.flicker = Flicker()
        self.still_start: int | None = None
        self.anchor: np.ndarray | None = None
        self.velocity: tuple[float, float] | None = None
        self.turns = 0
        self.shake_start = 0
        self.speed_peak = 0.0

    def _end_still(self, end: int):
        if self.still_start is not None and end - self.still_start >= self.freeze_us:
            self.events.append(
                risk(
                    "freeze",
                    TimeSpan(start_us=self.still_start, end_us=end),
                    "held_us",
                    end - self.still_start,
                    self.freeze_us,
                )
            )
        self.anchor = None
        self.still_start = None

    def _end_shake(self, end: int):
        if self.turns >= 3:
            self.events.append(
                risk(
                    "shake",
                    TimeSpan(start_us=self.shake_start, end_us=end),
                    "peak_velocity_change_px_s",
                    self.speed_peak,
                    25,
                )
            )
        self.turns = 0
        self.speed_peak = 0.0

    def push(self, image: Image) -> None:
        self.flicker.push(image)
        prev, self.previous = self.previous, image
        if prev is None:
            return
        span = prev.span
        dt = span.end_us - span.start_us
        if len(self.intervals) >= 4:
            threshold = max(80000, median(self.intervals) * 2.5)
            if dt >= threshold:
                self.events.append(risk("cadence_gap", span, "interval_us", dt, threshold))
        self.intervals.append(dt)
        cut = image.discontinuous_from(prev)
        identical = not cut and np.array_equal(image.rgb, prev.rgb)
        if identical and (image.native_rgb is not None or prev.native_rgb is not None):
            # Resampling can hide a small change or even a resolution switch.
            identical = np.array_equal(
                image.native_rgb if image.native_rgb is not None else image.rgb,
                prev.native_rgb if prev.native_rgb is not None else prev.rgb,
            )
        reference = prev.rgb if self.anchor is None else self.anchor
        if not cut and cv2.norm(reference, image.rgb, cv2.NORM_L1) / image.rgb.size <= 1.0:
            if self.anchor is None:
                self.anchor = prev.rgb
                self.still_start = span.start_us
        else:
            self._end_still(span.end_us)
        fit = None if cut else shared_estimate(prev, image)
        velocity = (fit[0] * 1e6 / dt, fit[1] * 1e6 / dt) if fit else None
        change = 0.0
        if self.velocity and velocity:
            x, y = self.velocity
            u, v = velocity
            if x * u + y * v < 0:
                change = hypot(u - x, v - y)
        if change >= 25:
            if not self.turns:
                self.shake_start = span.start_us
            self.turns += 1
            self.speed_peak = max(change, self.speed_peak)
        else:
            self._end_shake(span.start_us)
        self.velocity = velocity
        self.duplicate = identical

    def finish(self) -> Iterator[Finding]:
        if self.previous:
            self._end_still(self.previous.span.end_us)
            self._end_shake(self.previous.span.start_us)
        for event in self.flicker.finish():
            if event.span:
                self.events.append(
                    risk(
                        "flicker", event.span, "reversals", int(str(event.data["reversals"])), 3
                    )
                )
        yield from self.events
