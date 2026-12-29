from collections.abc import Iterator

import cv2
import numpy as np
from pydantic import JsonValue

from framescope.core import Finding, TimeSpan
from framescope.pipeline import Image


def vector(values: np.ndarray) -> list[JsonValue]:
    return values.tolist()


def shared_flow(previous: Image, current: Image) -> np.ndarray:
    """Forward displacement in pixels. Shared results must never be scaled in place."""
    key = ("motion.forward", previous.index)
    if key not in current.pair_cache:
        field = cv2.calcOpticalFlowFarneback(
            previous.gray, current.gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        field.flags.writeable = False
        current.pair_cache[key] = field
    result = current.pair_cache[key]
    assert isinstance(result, np.ndarray)
    return result


class Motion:
    """Dense optical flow in analysis pixels per second."""

    def __init__(self, *, per_frame: bool = False, threshold: float = 5):
        if threshold <= 0:
            raise ValueError("Expected positive speed threshold")
        self.threshold = threshold
        self.per_frame = per_frame
        self.previous: Image | None = None
        self.events: list[Finding] = []
        self.mode = ""
        self.start = self.end = 0
        self.last_speed: float | None = None
        self.last_mid = 0.0
        self.peak = 0.0
        self.peak_us = 0
        self.hist = np.zeros(8)
        self.grid = np.zeros(9)
        self.duration = 0

    def _close(self):
        if self.mode:
            self.events.append(
                Finding(
                    topic="video.motion.interval",
                    kind="inference",
                    span=TimeSpan(start_us=self.start, end_us=self.end),
                    data={"state": self.mode, "peak_px_s": self.peak, "peak_us": self.peak_us},
                )
            )
        self.mode = ""
        self.peak = 0.0

    def push(self, image: Image) -> None:
        prev, self.previous = self.previous, image
        if prev is None:
            return
        if image.discontinuous_from(prev) or min(image.gray.shape) < 8:
            self._close()
            self.last_speed = None
            return
        span = prev.span
        dt = span.end_us - span.start_us
        mid = (span.end_us + span.start_us) / 2
        flow = shared_flow(prev, image) * (1e6 / dt)
        x, y = flow[:, :, 0], flow[:, :, 1]
        speed = np.hypot(x, y)
        intensity = float(speed.mean())
        active = speed >= self.threshold
        # Direction is undefined for inactive pixels. Avoid full-frame angle and int64 arrays.
        angles = np.arctan2(y[active], x[active])
        bins = np.floor((angles + np.pi / 8) * 4 / np.pi).astype(np.int8) % 8
        hist = np.bincount(bins, minlength=8) / speed.size
        grid = cv2.resize(speed, (3, 3), interpolation=cv2.INTER_AREA).flatten()
        self.hist += hist * dt
        self.grid += grid * dt
        self.duration += dt
        mode = "moving" if active.mean() >= 0.03 else "still"
        if mode != self.mode:
            self._close()
            self.mode, self.start, self.peak_us = mode, span.start_us, span.start_us
        self.end = span.end_us
        if intensity > self.peak:
            self.peak, self.peak_us = intensity, span.start_us
        if self.per_frame:
            acceleration = (
                None
                if self.last_speed is None
                else (intensity - self.last_speed) * 1e6 / (mid - self.last_mid)
            )
            self.events.append(
                Finding(
                    topic="video.motion.flow",
                    kind="observation",
                    span=span,
                    data={
                        "speed_px_s": intensity,
                        "speed_change_px_s2": acceleration,
                        "dx_px_s": float(x.mean()),
                        "dy_px_s": float(y.mean()),
                        "active_fraction": float(active.mean()),
                        "grid_px_s": vector(grid),
                        "direction_fractions": vector(hist),
                    },
                )
            )
        self.last_speed, self.last_mid = intensity, mid

    def finish(self) -> Iterator[Finding]:
        self._close()
        yield Finding(
            topic="video.motion",
            kind="observation",
            data={
                "measured_us": self.duration,
                "direction_fractions": vector(self.hist / self.duration)
                if self.duration
                else None,
                "grid_px_s": vector(self.grid / self.duration) if self.duration else None,
            },
        )
        yield from self.events
