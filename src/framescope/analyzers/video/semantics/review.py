"""Conservative cross-checks. Never replace a model result with a motion label."""

import re
from collections.abc import Sequence

from pydantic import JsonValue

from .events import Observation

STOP = re.compile(r"停在|停下|停驶|停车|静止|停着|停靠|停止移动")
NEGATIVE = re.compile(r"没有|并未|尚未|未停|不确定|无法|可能|疑似|是否|不停|停车场|停车位")


def conflict(
    action: str,
    frames: Sequence[Observation],
    motion: dict[tuple[int, int], dict[str, JsonValue]],
    labels: dict[int, str],
) -> dict[str, JsonValue] | None:
    # A stop can describe just part of a window. Only flag sustained, consistent
    # motion of one dominant vehicle, with adequate coverage and valid fits.
    if not STOP.search(action) or NEGATIVE.search(action) or len(frames) < 5:
        return None
    track = frames[0].primary
    if track is None or labels.get(track) not in {"car", "truck", "bus", "motorcycle", "train"}:
        return None
    if any(f.primary != track for f in frames):
        return None
    directions = []
    for f in frames[:-1]:
        d = motion.get((f.span.start_us, track))
        if not d or d.get("state") == "unknown":
            continue
        if d.get("state") != "moving":
            return None
        directions.append(d.get("direction"))
    if len(directions) < max(4, 0.8 * (len(frames) - 1)):
        return None
    direction = max(directions, key=directions.count)
    if not direction or directions.count(direction) < 0.8 * len(directions):
        return None
    return {
        "reason": "stop_vs_relative_motion",
        "status": "needs_review",
        "track_id": track,
        "moving_pairs": len(directions),
        "total_pairs": len(frames) - 1,
        "relative_direction": direction,
    }
