"""Share one measurement pass, optionally enrich findings after shot detection."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from framescope.core import Finding, TimeSpan
from framescope.media import VideoReader
from framescope.media.timeline import timeline


@dataclass(frozen=True)
class Image:
    index: int
    span: TimeSpan
    rgb: np.ndarray
    native_rgb: np.ndarray | None = field(default=None, repr=False)
    pair_cache: dict[tuple[str, int], object] = field(
        default_factory=dict, init=False, repr=False
    )

    @cached_property
    def shot_thumbnail(self) -> np.ndarray:
        """Shared by the neural and spatial shot processors."""
        small = cv2.resize(self.rgb, (48, 27), interpolation=cv2.INTER_AREA)
        small.flags.writeable = False
        return small

    @cached_property
    def thumbnail(self) -> np.ndarray:
        return (
            cv2.resize(self.rgb, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
            / 255
        )

    def discontinuous_from(self, previous: "Image") -> bool:
        key = ("discontinuous", previous.index)
        if key not in self.pair_cache:
            self.pair_cache[key] = (
                self.rgb.shape != previous.rgb.shape
                or float(np.abs(self.thumbnail - previous.thumbnail).mean()) >= 0.23
            )
        return bool(self.pair_cache[key])

    @cached_property
    def mean_luma(self) -> float:
        return float(self.gray.mean()) / 255

    @cached_property
    def gray(self) -> np.ndarray:
        result = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        result.flags.writeable = False
        return result


class Processor(Protocol):
    def push(self, image: Image) -> None: ...
    def finish(self) -> Iterable[Finding]: ...


class VideoAnalysis:
    name = "video.analysis"
    version = "19"

    def __init__(
        self,
        *processors: Callable[[], Processor],
        stream_index: int | None = None,
        max_width: int = 640,
        enrich: Callable[[VideoReader, Iterable[Finding]], Iterable[Finding]] | None = None,
    ):
        if not processors or max_width < 1:
            raise ValueError("Choose processors and a positive max_width")
        self.enrich = enrich
        self.factories = processors
        self.stream_index = stream_index
        self.max_width = max_width

    def analyze(self, source: Path) -> Iterator[Finding]:
        reader = VideoReader(source, self.stream_index)
        findings = self._measure(reader)
        yield from self.enrich(reader, findings) if self.enrich else findings

    def _measure(self, video: VideoReader) -> Iterator[Finding]:
        readers = [factory() for factory in self.factories]
        source_hooks = [
            hook for r in readers if callable(hook := getattr(r, "push_source", None))
        ]
        # Offline detectors can finalize cuts only after the last frame.
        # Preserve output ordering even if a consumer precedes the detector.
        sources = [r for r in readers if getattr(r, "provides_shots", False)]
        source = sources[0] if len(sources) == 1 else None
        spans: list[TimeSpan] = []
        if source is not None:
            for reader in readers:
                bind = getattr(reader, "bind_shots", None)
                if bind is not None:
                    bind(spans)
        first = last = None
        low = high = None
        i = -1
        for i, item in enumerate(timeline(video.frames())):
            for hook in source_hooks:
                hook(item.frame, item.span)
            rgb = item.frame.to_ndarray(format="rgb24")
            native = rgb
            native.flags.writeable = False
            h, w = rgb.shape[:2]
            if w > self.max_width:
                rgb = cv2.resize(
                    rgb,
                    (self.max_width, max(1, round(h * self.max_width / w))),
                    interpolation=cv2.INTER_AREA,
                )
            rgb.flags.writeable = False
            image = Image(i, item.span, rgb, native if native is not rgb else None)
            for reader in readers:
                reader.push(image)
            if first is None:
                first = item.span.start_us
            if last is not None:
                delta = item.span.start_us - last.span.start_us
                low = min(low or delta, delta)
                high = max(high or delta, delta)
            last = item
        if first is None or last is None:
            raise ValueError("Empty video")
        yield Finding(
            topic="video.timeline",
            kind="observation",
            span=TimeSpan(start_us=first, end_us=last.span.end_us),
            data={
                "frames": i + 1,
                "min_interval_us": low,
                "max_interval_us": high,
                "estimated_end": last.estimated_end,
                "max_width": self.max_width,
                "requested_stream_index": self.stream_index,
            },
        )
        results = list(source.finish()) if source is not None else []
        spans.extend(f.span for f in results if f.topic == "video.shot" and f.span is not None)
        for reader in readers:
            yield from results if reader is source else reader.finish()
