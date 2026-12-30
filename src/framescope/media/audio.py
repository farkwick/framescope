"""Local audio decoding in bounded blocks on the source presentation timeline."""

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import av.error  # pyright: ignore[reportMissingModuleSource]
import numpy as np

from framescope.core import TimeSpan

from .timeline import to_us


@dataclass(frozen=True)
class Block:
    start_us: int
    rate: int
    stream: int
    samples: np.ndarray  # planar float32, native rate

    channel_names: tuple[str, ...] = ()

    def time(self, index: int) -> int:
        return self.start_us + round(index * 1_000_000 / self.rate)

    @property
    def span(self) -> TimeSpan:
        return TimeSpan(start_us=self.start_us, end_us=self.time(self.samples.shape[1]))

    def mono16(self) -> np.ndarray:
        return self.mono(16000)

    def mono(self, rate: int) -> np.ndarray:
        mono = self.samples.mean(axis=0, dtype=np.float32)
        if self.rate == rate:
            return mono
        frame = av.AudioFrame.from_ndarray(mono[None, :], format="fltp", layout="mono")
        frame.sample_rate = self.rate
        converter = av.AudioResampler(format="fltp", layout="mono", rate=rate)
        outputs = converter.resample(frame) + converter.resample(None)
        return (
            np.concatenate([x.to_ndarray()[0] for x in outputs])
            if outputs
            else np.empty(0, np.float32)
        )


@dataclass(frozen=True)
class AudioReader:
    source: Path
    stream_index: int | None = None

    def blocks(self) -> Iterator[Block]:
        try:
            with av.open(
                str(self.source.resolve(strict=True)), options={"protocol_whitelist": "file"}
            ) as container:
                stream = next(
                    (
                        s
                        for s in container.streams.audio
                        if self.stream_index in (None, s.index)
                    ),
                    None,
                )
                if stream is None:
                    raise ValueError("No matching audio stream")
                origin = offset = rate = count = 0
                names: tuple[str, ...] = ()
                parts: list[np.ndarray] = []
                converter = av.AudioResampler(format="fltp")
                for f in container.decode(stream):
                    if f.pts is None or not f.time_base:
                        raise ValueError("Missing audio timestamp")
                    base = Fraction(f.time_base.numerator, f.time_base.denominator)
                    ts = to_us(f.pts, base)
                    if rate == 0:
                        rate = f.sample_rate
                        names = tuple(c.name for c in f.layout.channels)
                        origin = ts
                    if rate != f.sample_rate or names != tuple(
                        c.name for c in f.layout.channels
                    ):
                        raise ValueError("Audio format changed midstream")
                    drift = ts - origin - round((offset + count) * 1e6 / rate)
                    if abs(drift) > max(2, round(1e6 * base)):
                        if drift < 0:
                            raise ValueError("Overlapping audio timestamps")
                        if parts:
                            yield Block(
                                origin + round(offset * 1e6 / rate),
                                rate,
                                stream.index,
                                np.concatenate(parts, axis=1),
                                names,
                            )
                        parts = []
                        origin, offset, count = ts, 0, 0
                    for out in converter.resample(f):
                        a = out.to_ndarray()
                        if not np.isfinite(a).all():
                            raise ValueError("Non-finite audio sample")
                        pos = 0
                        while pos < a.shape[1]:
                            size = min(a.shape[1] - pos, rate * 30 - count)
                            parts.append(a[:, pos : pos + size])
                            count += size
                            pos += size
                            if count == rate * 30:
                                yield Block(
                                    origin + round(offset * 1e6 / rate),
                                    rate,
                                    stream.index,
                                    np.concatenate(parts, axis=1),
                                    names,
                                )
                                offset += count
                                count = 0
                                parts = []
                if parts:
                    yield Block(
                        origin + round(offset * 1e6 / rate),
                        rate,
                        stream.index,
                        np.concatenate(parts, axis=1),
                        names,
                    )
                elif not offset:
                    raise ValueError("Empty audio stream")
        except av.error.FFmpegError as exc:
            raise RuntimeError(f"Cannot decode audio from {self.source.name}") from exc
