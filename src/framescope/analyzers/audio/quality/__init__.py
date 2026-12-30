"""Whole-stream EBU R128 using FFmpeg's native channel layout and true-peak meter."""

import re
import shutil
import subprocess
from collections import deque
from pathlib import Path

from framescope.core import Finding, TimeSpan


def loudness(source: Path, stream: int, span: TimeSpan, *, decoded_seconds: float) -> Finding:
    tool = shutil.which("ffmpeg")
    if not tool:
        raise RuntimeError("--loudness requires ffmpeg with ebur128")
    tail: deque[bytes] = deque(maxlen=32)
    momentary = short = short_min = None
    short_windows = 0
    pattern = re.compile(rb"\bM:\s*([-+0-9.]+)\s+S:\s*([-+0-9.]+)")
    with subprocess.Popen(
        [
            tool,
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-xerror",
            "-i",
            str(source.resolve()),
            "-map",
            f"0:{stream}",
            "-af",
            "ebur128=peak=true:framelog=info",
            "-f",
            "null",
            "-",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    ) as run:
        assert run.stderr is not None
        for line in run.stderr:
            tail.append(line)
            match = pattern.search(line) if b"Parsed_ebur128" in line else None
            if match:
                m, s = map(float, match.groups())
                if m > -120:
                    momentary = m if momentary is None else max(momentary, m)
                if s > -120:
                    short_windows += 1
                    short_min = s if short_min is None else min(short_min, s)
                    short = s if short is None else max(short, s)
    summary = b"".join(tail).decode(errors="replace").rsplit("Summary:", 1)[-1]
    if run.returncode:
        raise RuntimeError(f"Audio metering failed: {summary[-400:]}")

    def metric(name: str) -> float | None:
        m = re.search(r"^\s*" + name + r":\s+(-?inf|[-+\d.]+)", summary, re.MULTILINE)
        if not m:
            raise RuntimeError("Incomplete FFmpeg EBU R128 summary")
        return None if "inf" in m[1] else float(m[1])

    level, peak = metric("I"), metric("Peak")
    if level is not None and level <= -70:
        level = None
    lra = metric("LRA") if level is not None and decoded_seconds >= 3 else None
    # Startup values can distort FFmpeg's LRA for short, constant signals.
    # Preserve the reading and flag estimates beyond the observed range.
    review = None
    if lra is not None:
        if short_windows < 2 or short is None or short_min is None:
            review = "insufficient_short_term_windows"
        elif lra > short - short_min + 0.2:
            review = "outside_observed_short_term_range"
    return Finding(
        topic="audio.loudness",
        kind="observation",
        span=span,
        data={
            "stream_index": stream,
            "integrated_lufs": level,
            "lra_lu": lra,
            "lra_review": review,
            "short_term_windows": short_windows,
            "true_peak_dbtp": peak,
            "max_momentary_lufs": momentary if decoded_seconds >= 0.4 else None,
            "max_short_term_lufs": short if decoded_seconds >= 3 else None,
            "peak_to_loudness_db": round(peak - level, 1)
            if peak is not None and level is not None
            else None,
            "above_full_scale": peak is not None and peak > 0,
            "method": "ffmpeg.ebur128",
            "scope": "decoded_samples",
        },
    )
