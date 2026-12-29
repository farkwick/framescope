"""Bounded separation with explicit segment/source provenance."""

import wave
from collections.abc import Iterator
from pathlib import Path

import av
import numpy as np

from framescope.core import Finding
from framescope.infrastructure.models.stems import Separator
from framescope.media.audio import Block

from ..levels import db

RATE = 44100


def stereo(b: Block) -> np.ndarray:
    if len(b.samples) > 2:
        raise ValueError("Separation expects mono or stereo")
    x = np.broadcast_to(b.samples, (2, b.samples.shape[1])).copy()
    if b.rate == RATE:
        return x
    frame = av.AudioFrame.from_ndarray(x, format="fltp", layout="stereo")
    frame.sample_rate = b.rate
    resampler = av.AudioResampler(format="fltp", layout="stereo", rate=RATE)
    parts = resampler.resample(frame) + resampler.resample(None)
    if not parts:
        raise ValueError("Source too short to resample")
    return np.concatenate([p.to_ndarray() for p in parts], axis=1)


def analyze_stems(b: Block, model: Separator, folder: Path | None) -> Iterator[Finding]:
    mix = stereo(b)
    stems = model.split(mix)
    if not stems:
        raise ValueError("No stems returned")
    for name, x in stems.items():
        if (
            not name.isidentifier()
            or x.ndim != 2
            or x.shape[1] != mix.shape[1]
            or len(x) not in (1, 2)
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"Invalid stem {name}")
    for name, x in stems.items():
        dest = None
        if folder:
            folder.mkdir(parents=True, exist_ok=True)
            dest = folder / f"{b.stream}_{b.start_us}_{name}.wav"
            with dest.open("xb") as raw, wave.open(raw, "wb") as f:
                f.setparams((len(x), 2, RATE, 0, "NONE", "NONE"))
                f.writeframes(np.rint(np.clip(x.T, -1, 1) * 32767).astype("<i2").tobytes())
        power = np.mean(np.square(x, dtype=float), axis=0)
        starts = np.arange(0, len(power), RATE // 10)
        energies = np.add.reduceat(power, starts) / np.diff(np.append(starts, len(power)))
        peak = int(np.argmax(energies))
        yield Finding(
            topic="audio.stem",
            kind="inference",
            span=b.span,
            data={
                "model": model.model,
                "stem": name,
                "stream_index": b.stream,
                "rate": RATE,
                "channels": len(x),
                "samples": len(power),
                "path": str(dest) if dest else None,
                "rms_dbfs": db(float(power.mean()) ** 0.5),
                "peak_dbfs": db(float(abs(x).max())),
                "peak_window_start_us": b.start_us + 100000 * peak if energies[peak] else None,
                "active_fraction": round(float(np.mean(energies > 1e-5)), 4),
            },
        )
