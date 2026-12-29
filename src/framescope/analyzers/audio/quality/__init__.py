"""Whole-stream EBU R128 using FFmpeg's native channel layout and true-peak meter."""

import re
import shutil
import subprocess
from pathlib import Path

from framescope.core import Finding, TimeSpan


def loudness(source: Path, stream: int, span: TimeSpan) -> Finding:
    tool = shutil.which("ffmpeg")
    if not tool:
        raise RuntimeError("--loudness requires ffmpeg with ebur128")
    run = subprocess.run(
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
            "ebur128=peak=true:framelog=verbose",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    summary = run.stderr.decode(errors="replace").rsplit("Summary:", 1)[-1]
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
    return Finding(
        topic="audio.loudness",
        kind="observation",
        span=span,
        data={
            "stream_index": stream,
            "integrated_lufs": level,
            "lra_lu": metric("LRA")
            if level is not None and span.end_us - span.start_us >= 3000000
            else None,
            "true_peak_dbtp": peak,
            "above_full_scale": peak is not None and peak > 0,
            "method": "ffmpeg.ebur128",
            "scope": "decoded_samples",
        },
    )
