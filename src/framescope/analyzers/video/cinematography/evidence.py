"""Short source-time windows for motion evidence, independent of mode changes."""

from collections.abc import Iterator
from itertools import pairwise
from math import hypot, log, radians, sqrt
from statistics import median

from pydantic import JsonValue

from framescope.analyzers.video.subject_motion import SubjectMotion
from framescope.analyzers.video.subject_motion.analysis import displacement
from framescope.core import Finding, TimeSpan

from .scale import Frame

Rates = tuple[float, float, float, float]


def _stability(values: list[Rates], times: list[float]) -> dict[str, JsonValue]:
    # Evaluate rotation and scale at half a frame radius. Remove a local linear
    # velocity trend so a smooth acceleration does not count as repeated jolts.
    vectors = [(x, y, z / 2, radians(angle) / 2) for x, y, z, angle in values]
    mid = [(a + b) / 2 for a, b in pairwise(times)]
    energy = duration = 0.0
    spikes = 0
    for i in range(1, len(vectors) - 1):
        t = (mid[i] - mid[i - 1]) / (mid[i + 1] - mid[i - 1])
        residual = hypot(
            *(b - (a + (c - a) * t) for a, b, c in zip(*vectors[i - 1 : i + 2], strict=True))
        )
        dt = times[i + 1] - times[i]
        energy += residual**2 * dt
        duration += dt
        spikes += int(residual >= 0.08)
    rms = sqrt(energy / duration)
    state = "smooth" if rms < 0.025 else "variable"
    if rms >= 0.08 and spikes >= max(3, (len(values) - 2) * 0.3):
        state = "shake_candidate"
    return {"stability": state, "velocity_residual_rms_s": rms, "high_residual_pairs": spikes}


def _subject(
    frames: list[Frame], values: list[Rates], motion: SubjectMotion, start: int
) -> dict[str, JsonValue]:
    items = [f.item for f in frames if f.item is not None]
    x, y = items[0].center
    excursion = max(hypot(s.center[0] - x, s.center[1] - y) for s in items)
    dx = dy = path = 0.0
    scales = [0.0]
    for offset, item in enumerate(items[:-1], 1):
        _, _, size, fit = motion.pairs[start + offset]
        assert fit is not None
        w, h = size
        u, v = displacement((item.center[0] * w, item.center[1] * h), size, fit)
        dx += u / w
        dy += v / h
        path += hypot(u / w, v / h)
        scales.append(scales[-1] + log(fit[3]))
    distance = hypot(dx, dy)
    seconds = (frames[-1].span.start_us - frames[0].span.start_us) / 1e6
    coherent = distance >= max(0.02, 0.04 * seconds) and distance >= 0.7 * path
    locked = excursion <= 0.03
    sx, sy = items[-1].center
    drift = hypot(sx - x - dx, sy - y - dy)
    translating = median(hypot(vx, vy) for vx, vy, _, _ in values) >= 0.025
    n = max(2, len(items) // 4)

    def change(seq: list[float]) -> float:
        return median(seq[-n:]) - median(seq[:n])

    background = change(scales)
    # A moving subject may drift within the composition despite a coordinated pan.
    # Compare its entire screen excursion to the compensated motion, not just endpoints.
    if translating and coherent and excursion <= min(0.12, 0.4 * drift):
        relation = "follow_candidate" if locked else "partial_follow_candidate"
    elif locked:
        relation = "screen_locked"
    elif drift >= 0.04 and hypot(sx - x, sy - y) >= 0.04:
        relation = "independent_candidate"
    else:
        relation = "mixed"
    data: dict[str, JsonValue] = {
        "track_id": frames[0].track,
        "relation": relation,
        "screen_locked": locked,
        "screen_excursion": excursion,
        "background_displacement": distance,
        "compensated_drift": drift,
        "background_log_scale": background,
        "subject_log_scale": None,
        "scale_relation": None,
    }
    # Compare median log-linear extent at the two ends. A clipped silhouette
    # or a changing detector class is not a reliable size reference.
    if any(
        s.area <= 0 or min(s.room.values()) <= 0 or s.label != items[0].label for s in items
    ):
        return data
    subject = change([log(s.area) / 2 for s in items])
    data["subject_log_scale"] = subject
    if abs(background) >= 0.035:
        delta = abs(subject - background)
        if delta <= max(0.015, abs(background) * 0.25):
            data["scale_relation"] = "shared_scale"
        elif delta >= max(0.035, abs(background) * 0.5):
            data["scale_relation"] = "differential_scale"
    return data


def evidence(
    frames: list[Frame], rates: list[Rates | None], motion: SubjectMotion
) -> Iterator[Finding]:
    for subject in (False, True):
        values: list[Rates] = []
        for i, rate in enumerate(rates):
            a, b = frames[i : i + 2]
            valid = rate is not None and (
                not subject or (a.same(b) and a.item is not None and b.item is not None)
            )
            if valid and rate is not None:
                values.append(rate)
            end = i + int(valid)
            start = end - len(values)
            elapsed = frames[end].span.start_us - frames[start].span.start_us
            if valid and elapsed < 600_000 and i + 1 < len(rates):
                continue
            if len(values) >= 5 and elapsed >= 160_000:
                group = frames[start : end + 1]
                begin = group[0].span.start_us
                times = [(f.span.start_us - begin) / 1e6 for f in group]
                data = (
                    _subject(group, values, motion, start)
                    if subject
                    else _stability(values, times)
                )
                yield Finding(
                    topic="video.camera_motion.subject"
                    if subject
                    else "video.camera_motion.stability",
                    kind="inference",
                    span=TimeSpan(start_us=begin, end_us=group[-1].span.start_us),
                    data={
                        "shot": group[0].shot,
                        "frame": group[0].index,
                        "end_frame": group[-1].index,
                        "pairs": len(values),
                        **data,
                    },
                )
            values = []
