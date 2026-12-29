from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from pydantic import JsonValue

from framescope.core import Finding
from framescope.infrastructure.models import Session
from framescope.media.sampling import SampleClock
from framescope.pipeline import Image

from .model import MODEL_KEY, estimate, save_map
from .spatial import layers
from .temporal import stabilize


class Depth:
    """Sample by presentation time, with a reset sample after large frame changes."""

    def __init__(
        self,
        session: Session,
        *,
        interval_us: int | None = None,
        directory: Path | None = None,
        stabilize_depth: bool = False,
    ):
        if interval_us is None:
            interval_us = 0 if stabilize_depth else 500000
        if stabilize_depth and interval_us:
            raise ValueError("Depth stabilization requires every frame")
        self.stabilize_depth = stabilize_depth
        self.history: np.ndarray | None = None
        if interval_us < 0:
            raise ValueError("Expected nonnegative depth interval")
        self.session = session
        self.directory = directory
        self.interval = interval_us
        self.clock = SampleClock(interval_us)
        self.previous: Image | None = None
        self.last_grid: np.ndarray | None = None
        self.last_time: int | None = None
        self.events: list[Finding] = []
        self.valid = 0

    def push(self, image: Image) -> None:
        prev, self.previous = self.previous, image
        start = image.span.start_us
        cut = prev is None or image.discontinuous_from(prev)
        if not self.clock.due(start, reset=cut):
            return
        depth = estimate(self.session, image.rgb)
        fraction = 0.0
        if self.stabilize_depth:
            if prev is not None and self.history is not None and depth.relative is not None:
                filtered, fraction = stabilize(prev, image, self.history, depth.relative)
                depth = replace(depth, relative=filtered)
            self.history = depth.relative
        files: dict[str, str] = {}
        if self.directory is not None:
            if not self.events:
                self.directory.mkdir(parents=True, exist_ok=False)
            files = save_map(self.directory, image.index, depth)
        data: dict[str, JsonValue] = {
            "frame": image.index,
            "p02": depth.low,
            "p98": depth.high,
            "reason": depth.reason,
            "width": image.rgb.shape[1],
            "height": image.rgb.shape[0],
        }
        if self.stabilize_depth:
            data["stabilized_fraction"] = fraction
        if depth.relative is None:
            self.last_grid = None
        else:
            self.valid += 1
            spatial, labels, edges = layers(image, prev, depth.relative)
            data.update(spatial)
            grid = cv2.resize(depth.relative, (32, 18), interpolation=cv2.INTER_AREA)
            if not cut and self.last_grid is not None:
                data["change_from_us"] = self.last_time
                data["layout_change"] = float(np.abs(grid - self.last_grid).mean())
            self.last_grid = grid
            self.last_time = start
            if self.directory is not None:
                for key, mask in (("bands", labels * 127), ("edges", edges * 255)):
                    name = f"{image.index:08d}-{key}.png"
                    ok, buf = cv2.imencode(".png", mask)
                    if not ok:
                        raise RuntimeError("Spatial map encoding failed")
                    with (self.directory / name).open("xb") as file:
                        file.write(buf.tobytes())
                    files[key] = name
        if files:
            data["files"] = {**files}
        self.events.append(
            Finding(topic="video.depth.frame", kind="inference", span=image.span, data=data)
        )

    def finish(self) -> Iterator[Finding]:
        yield Finding(
            topic="video.depth",
            kind="inference",
            data={
                "model": MODEL_KEY,
                "device": self.session.device,
                "interval_us": self.interval,
                "samples": len(self.events),
                "valid_samples": self.valid,
                "scale": "relative_near_high",
                "stabilize_depth": self.stabilize_depth,
            },
        )
        yield from self.events
