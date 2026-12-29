from collections.abc import Callable, Iterator

import cv2
import numpy as np
from pydantic import JsonValue

from framescope.core import Finding, TimeSpan
from framescope.media.sampling import SampleClock
from framescope.pipeline import Image

from .maps import Maps, compute


def describe(a: np.ndarray) -> dict[str, JsonValue]:
    h, w = a.shape
    peak = float(a.max())
    if peak < 0.055 or a.size < 2:
        return {"center": None, "concentration": None, "regions": [], "competition": None}
    mass = a.astype(float) ** 2
    mass /= mass.sum()
    y, x = np.indices(a.shape)
    center = [float((mass * (x + 0.5)).sum() / w), float((mass * (y + 0.5)).sum() / h)]
    nz = mass[mass > 0]
    concentration = float(np.clip(1 + (nz * np.log(nz)).sum() / np.log(a.size), 0, 1))
    mask = (a >= peak * 0.42).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    weights = np.bincount(labels.ravel().astype(np.intp), weights=mass.ravel(), minlength=count)
    regions: list[JsonValue] = []
    shares = []
    for i in np.argsort(-weights[1:]) + 1:
        left, top, bw, bh, area = stats[i]
        if area < max(3, a.size * 0.001) or weights[i] < 0.025:
            continue
        shares.append(float(weights[i]))
        regions.append(
            {
                "box": [float(left / w), float(top / h), float(bw / w), float(bh / h)],
                "share": float(weights[i]),
            }
        )
        if len(regions) == 5:
            break
    return {
        "center": [*center],
        "concentration": concentration,
        "regions": regions,
        "competition": shares[1] / shares[0] if len(shares) > 1 else 0.0,
    }


class Saliency:
    """Stream maps to an optional local consumer; only structured data enters reports."""

    def __init__(
        self, *, per_frame: bool = False, on_maps: Callable[[Image, Maps], None] | None = None
    ):
        self.per_frame = per_frame
        self.on_maps = on_maps
        self.previous: Image | None = None
        self.events: list[Finding] = []
        self.frames = self.located = self.competitions = 0
        self.start = self.end = 0
        self.clock = SampleClock(500000)

    def push(self, image: Image) -> None:
        maps = compute(image, self.previous)
        if not self.frames:
            self.start = image.span.start_us
        self.frames += 1
        self.end = image.span.end_us
        data = describe(maps.combined)
        self.located += int(data["center"] is not None)
        ratio = data["competition"]
        competing = isinstance(ratio, float) and ratio >= 0.6
        self.competitions += int(competing)
        if self.per_frame or self.clock.due(
            image.span.start_us, reset=maps.compensation == "unavailable"
        ):
            data.update(
                {
                    "frame": image.index,
                    "competition_candidate": competing,
                    "static_peak": float(maps.static.max()),
                    "motion_peak": float(maps.motion.max())
                    if maps.motion is not None
                    else None,
                    "compensation": maps.compensation,
                }
            )
            self.events.append(
                Finding(
                    topic="video.saliency.frame", kind="inference", span=image.span, data=data
                )
            )
        if self.on_maps:
            self.on_maps(image, maps)
        self.previous = image

    def finish(self) -> Iterator[Finding]:
        yield Finding(
            topic="video.saliency",
            kind="inference",
            span=TimeSpan(start_us=self.start, end_us=self.end),
            data={
                "frames": self.frames,
                "located_frames": self.located,
                "competition_frames": self.competitions,
                "samples": len(self.events),
            },
        )
        yield from self.events
