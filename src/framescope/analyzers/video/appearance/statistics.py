from collections.abc import Iterator

import cv2
import numpy as np
from pydantic import JsonValue

from framescope.core import Finding, TimeSpan
from framescope.pipeline import Image


class Appearance:
    """Time-weighted frame statistics at analysis resolution."""

    def __init__(self, per_frame: bool = False):
        self.per_frame = per_frame
        self.details: list[Finding] = []
        self.total = 0
        self.start = 0
        self.sums = np.zeros(6 + 16 + 12)

    @staticmethod
    def _data(v: np.ndarray) -> dict[str, JsonValue]:
        return {
            "brightness": float(v[0]),
            "contrast": float(v[1]),
            "saturation": float(v[2]),
            "rgb_mean": v[3:6].tolist(),
            "luma_histogram": v[6:22].tolist(),
            "hue_histogram": v[22:].tolist(),
        }

    def push(self, image: Image) -> None:
        gray = image.gray
        hsv = cv2.cvtColor(image.rgb, cv2.COLOR_RGB2HSV)
        luma = cv2.calcHist([gray], [0], None, [16], [0, 256]).ravel() / gray.size
        # Exclude near-gray pixels whose hue is undefined.
        mask = cv2.inRange(hsv, (0, 26, 16), (179, 255, 255))
        hues = cv2.calcHist([hsv], [0], mask, [12], [0, 180]).ravel() / gray.size
        metrics = np.array(
            [
                gray.mean() / 255,
                gray.std() / 255,
                cv2.mean(hsv)[1] / 255,
                *(v / 255 for v in cv2.mean(image.rgb)[:3]),
                *luma,
                *hues,
            ],
            dtype=float,
        )
        if not self.total:
            self.start = image.span.start_us
        duration = image.span.end_us - image.span.start_us
        self.sums += metrics * duration
        self.total += duration
        if self.per_frame:
            self.details.append(
                Finding(
                    topic="video.appearance.frame",
                    kind="observation",
                    span=image.span,
                    data=self._data(metrics),
                )
            )

    def finish(self) -> Iterator[Finding]:
        yield Finding(
            topic="video.appearance",
            kind="observation",
            span=TimeSpan(start_us=self.start, end_us=self.start + self.total),
            data=self._data(self.sums / self.total),
        )
        yield from self.details
