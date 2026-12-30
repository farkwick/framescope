"""Source code values and sampled RGB scopes, kept in separate measurement domains."""

from collections.abc import Iterator
from typing import cast

import av
import numpy as np
from pydantic import JsonValue

from framescope.core import Finding, TimeSpan
from framescope.media.sampling import SampleClock
from framescope.pipeline import Image

from .palette import _sample_grid

SIZE = 64


def source_values(frame: av.VideoFrame) -> dict[str, JsonValue]:
    fmt = frame.format
    bits = fmt.components[0].bits
    trc = getattr(frame, "color_trc", 2)
    primaries = getattr(frame, "color_primaries", 2)
    matrix = frame.colorspace
    signal_range = {1: "limited", 2: "full"}.get(frame.color_range)
    transfer = {
        1: "BT709",
        6: "SMPTE170M",
        13: "sRGB",
        14: "BT2020_10",
        15: "BT2020_12",
        16: "PQ",
        18: "HLG",
    }.get(trc)
    data: dict[str, JsonValue] = {
        "pixel_format": fmt.name,
        "bit_depth": bits,
        "range": signal_range,
        "transfer": transfer,
        "transfer_id": trc,
        "primaries_id": primaries,
        "matrix_id": matrix,
        "primaries": {
            1: "BT709",
            5: "BT470BG",
            6: "SMPTE170M",
            9: "BT2020",
            11: "DCI-P3",
            12: "P3-D65",
        }.get(primaries),
        "matrix": {
            0: "RGB",
            1: "BT709",
            5: "BT470BG",
            6: "SMPTE170M",
            9: "BT2020_NCL",
            10: "BT2020_CL",
        }.get(matrix),
        "luma_min": None,
        "luma_max": None,
        "below_range_fraction": None,
        "above_range_fraction": None,
    }
    # Only planar integer YUV stores unshifted Y codes in an isolated first plane.
    if fmt.name.startswith(("yuv", "yuva")) and fmt.is_planar and 8 <= bits <= 16:
        p = frame.planes[0]
        dtype = np.dtype("u1" if bits == 8 else ">u2" if fmt.is_big_endian else "<u2")
        y = np.ndarray(
            (frame.height, frame.width),
            dtype=dtype,
            buffer=p,
            strides=(p.line_size, dtype.itemsize),
        )
        data.update(luma_min=int(y.min()), luma_max=int(y.max()))
        if signal_range:
            low, high = (
                (16 << (bits - 8), 235 << (bits - 8))
                if signal_range == "limited"
                else (0, 2**bits - 1)
            )
            data.update(
                below_range_fraction=float(np.mean(y < low)),
                above_range_fraction=float(np.mean(y > high)),
            )
    return data


class Scopes:
    def __init__(self, interval_us: int = 500000):
        self.clock = SampleClock(interval_us)
        self.samples: list[Finding] = []
        self.hist = np.zeros((5, SIZE, SIZE), dtype=np.int64)
        self.pending: dict[str, JsonValue] | None = None

    def push_source(self, frame: av.VideoFrame, span: TimeSpan) -> None:
        if self.clock.due(span.start_us):
            self.pending = source_values(frame)

    def push(self, image: Image) -> None:
        if self.pending is None:
            return
        data, self.pending = self.pending, None
        rgb = image.native_rgb if image.native_rgb is not None else image.rgb
        h, w = rgb.shape[:2]
        rows, cols = _sample_grid(h, w)
        pixels = rgb[rows, cols].reshape(-1, 3).astype(float)
        r, g, b = pixels.T
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        x = cols.ravel() * SIZE // w

        def bins(v: np.ndarray) -> np.ndarray:
            return np.clip(v * SIZE / 256, 0, SIZE - 1).astype(np.intp)

        for i, channel in enumerate((y, r, g, b)):
            self.hist[i] += np.bincount(bins(channel) * SIZE + x, minlength=SIZE**2).reshape(
                SIZE, SIZE
            )
        cb = bins(128 + (b - y) / 1.8556)
        cr = bins(128 + (r - y) / 1.5748)
        self.hist[4] += np.bincount(cr * SIZE + cb, minlength=SIZE**2).reshape(SIZE, SIZE)
        neutral = (np.ptp(pixels, axis=1) <= 24) & (y >= 32) & (y <= 220)
        data.update(
            frame=image.index,
            near_black_fraction=float(np.mean(y <= 4)),
            near_white_fraction=float(np.mean(y >= 251)),
            neutral_rgb_bias=(pixels[neutral] - y[neutral, None]).mean(axis=0).round(2).tolist()
            if neutral.sum() >= 32
            else None,
        )
        self.samples.append(
            Finding(topic="video.signal.sample", kind="observation", span=image.span, data=data)
        )

    def finish(self) -> Iterator[Finding]:
        if self.samples:
            yield Finding(
                topic="video.scopes",
                kind="observation",
                data={
                    "domain": "decoded_rgb8_bt709_coefficients",
                    "size": SIZE,
                    "samples": len(self.samples),
                    "interval_us": self.clock.interval_us,
                    "waveform": cast(JsonValue, self.hist[0].tolist()),
                    "rgb_parade": cast(JsonValue, self.hist[1:4].tolist()),
                    "vectorscope": cast(JsonValue, self.hist[4].tolist()),
                },
            )
            yield from self.samples
