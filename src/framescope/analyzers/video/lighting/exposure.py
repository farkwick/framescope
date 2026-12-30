from collections.abc import Iterator

import cv2
import numpy as np
from pydantic import JsonValue

from framescope.core import Finding, TimeSpan
from framescope.pipeline import Image


def measure(gray: np.ndarray) -> np.ndarray:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(float) / gray.size
    cumulative = hist.cumsum()
    p05, p95 = np.searchsorted(cumulative, [0.05, 0.95])
    grid = cv2.resize(gray.astype(np.float32), (3, 3), interpolation=cv2.INTER_AREA) / 255
    return np.array(
        [
            gray.mean() / 255,
            hist[:64].sum(),
            hist[64:192].sum(),
            hist[192:].sum(),
            hist[:5].sum(),
            hist[251:].sum(),
            (p95 - p05) / 255,
            *grid.flatten(),
        ]
    )


def describe(v: np.ndarray) -> dict[str, JsonValue]:
    return {
        "mean_luma": float(v[0]),
        "shadow_fraction": float(v[1]),
        "midtone_fraction": float(v[2]),
        "highlight_fraction": float(v[3]),
        "near_black_fraction": float(v[4]),
        "near_white_fraction": float(v[5]),
        "p95_p05_range": float(v[6]),
        "grid_luma": v[7:].tolist(),
        "spatial_contrast": float(np.ptp(v[7:])),
    }


class Flicker:
    def __init__(self):
        self.events: list[Finding] = []
        self.previous: Image | None = None
        self.last = 0.0
        self.delta = 0.0
        self.turns = 0
        self.run_start = 0
        self.start = self.end = 0

    def _close(self):
        if self.turns >= 3:
            self.events.append(
                Finding(
                    topic="video.lighting.flicker",
                    kind="inference",
                    span=TimeSpan(start_us=self.run_start, end_us=self.end),
                    data={"reversals": self.turns},
                )
            )
        self.turns = 0
        self.delta = 0

    def push(self, image: Image) -> None:
        brightness = image.mean_luma
        prev = self.previous
        if prev is None:
            self.start = image.span.start_us
        else:
            delta = brightness - self.last
            if abs(delta) < 0.04 or image.discontinuous_from(prev):
                self._close()
            else:
                if delta * self.delta < 0:
                    self.turns += 1
                else:
                    self._close()
                    self.run_start = prev.span.start_us
                self.delta = delta
        self.last = brightness
        self.end = image.span.end_us
        self.previous = image

    def finish(self) -> Iterator[Finding]:
        self._close()
        yield from self.events


class Lighting:
    def __init__(self, *, per_frame: bool = False, per_shot: bool = False):
        self.per_shot = per_shot
        self.shots: list[TimeSpan] = []
        self.samples: list[tuple[TimeSpan, np.ndarray]] = []
        self.per_frame = per_frame
        self.events: list[Finding] = []
        self.start = self.end = 0
        self.flicker = Flicker()
        self.previous_seen = False
        self.sums = np.zeros(16)

    def bind_shots(self, shots: list[TimeSpan]) -> None:
        self.shots = shots

    def push(self, image: Image) -> None:
        if not self.previous_seen:
            self.start = image.span.start_us
            self.previous_seen = True
        self.end = image.span.end_us
        self.flicker.push(image)
        values = measure(image.gray)
        self.sums += values * (image.span.end_us - image.span.start_us)
        if self.per_shot:
            self.samples.append((image.span, values))
        if self.per_frame:
            self.events.append(
                Finding(
                    topic="video.lighting.frame",
                    kind="observation",
                    span=image.span,
                    data=describe(values),
                )
            )

    def finish(self) -> Iterator[Finding]:
        self.events.extend(self.flicker.finish())
        span = TimeSpan(start_us=self.start, end_us=self.end)
        avg = self.sums / (self.end - self.start)
        yield Finding(topic="video.lighting", kind="observation", span=span, data=describe(avg))
        key = "high" if avg[3] >= 0.6 else "low" if avg[1] >= 0.6 else "mixed"
        yield Finding(
            topic="video.lighting.key", kind="inference", span=span, data={"candidate": key}
        )
        yield from self.events

        if self.per_shot:
            i = 0
            for shot in self.shots:
                total = np.zeros(16)
                duration = 0
                while i < len(self.samples) and self.samples[i][0].start_us < shot.end_us:
                    frame, values = self.samples[i]
                    i += 1
                    if frame.start_us >= shot.start_us and frame.end_us <= shot.end_us:
                        dt = frame.end_us - frame.start_us
                        total += values * dt
                        duration += dt
                if duration:
                    yield Finding(
                        topic="video.lighting.shot",
                        kind="observation",
                        span=shot,
                        data=describe(total / duration),
                    )
