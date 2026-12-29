"""Local, presentation-order access to decoded video."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import av
import av.error  # pyright: ignore[reportMissingModuleSource]
import av.stream  # pyright: ignore[reportMissingModuleSource]

from .timeline import timeline


@dataclass(frozen=True)
class VideoReader:
    source: Path
    stream_index: int | None = None

    def frames(self, *, step: int = 1, seek_us: int | None = None) -> Iterator[av.VideoFrame]:
        """Yield every nth frame. A seek starts at the preceding keyframe."""
        if step < 1:
            raise ValueError("step must be positive")
        try:
            with av.open(
                str(self.source.resolve(strict=True)), options={"protocol_whitelist": "file"}
            ) as container:
                streams = [
                    s
                    for s in container.streams.video
                    if not s.disposition & av.stream.Disposition.attached_pic
                    and self.stream_index in (None, s.index)
                ]
                if not streams:
                    raise ValueError("No matching video stream (cover images excluded)")
                stream = streams[0]
                if seek_us is not None:
                    if not stream.time_base:
                        raise ValueError("Cannot seek without stream time base")
                    container.seek(
                        seek_us
                        * stream.time_base.denominator
                        // (1_000_000 * stream.time_base.numerator),
                        stream=stream,
                        backward=True,
                    )
                found = False
                for i, frame in enumerate(container.decode(stream)):
                    found = True
                    if i % step == 0:
                        yield frame
                if not found:
                    raise ValueError("No video frames decoded")
        except av.error.FFmpegError as exc:
            raise RuntimeError(f"Video decoding failed for {self.source.name}: {exc}") from exc

    def frame(self, index: int) -> av.VideoFrame:
        """Exact zero-based access without assuming constant frame rate."""
        if index < 0:
            raise IndexError(index)
        for i, frame in enumerate(self.frames()):
            if i == index:
                return frame
        raise IndexError(index)

    def at_us(self, time_us: int) -> av.VideoFrame:
        """Return the frame displayed at a source timestamp."""

        def locate(seek: int | None):
            for item in timeline(self.frames(seek_us=seek)):
                if item.span.start_us > time_us:
                    break
                if time_us < item.span.end_us:
                    return item.frame
            return None

        try:
            match = locate(time_us)
        except (RuntimeError, ValueError):
            match = None
        if match is None:
            match = locate(None)
        if match is None:
            raise IndexError(time_us)
        return match

    def adaptive(self, *, max_gap_us: int = 1_000_000, change: float = 0.1):
        """Sample on accumulated visual change or elapsed presentation time."""
        import numpy as np

        if max_gap_us <= 0 or not 0 < change <= 1:
            raise ValueError("Invalid sampling settings")
        reference = None
        last = 0
        for item in timeline(self.frames()):
            thumb = (
                item.frame.reformat(width=48, height=27, format="rgb24")
                .to_ndarray()
                .astype(np.int16)
            )
            if (
                reference is None
                or item.span.start_us - last >= max_gap_us
                or np.abs(thumb - reference).mean() >= 255 * change
            ):
                yield item
                reference = thumb
                last = item.span.start_us
