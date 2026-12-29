"""Infer apparent camera motion from background motion, never across cuts."""

from collections.abc import Iterator
from itertools import pairwise
from math import hypot, log
from statistics import median

from framescope.analyzers.video.subject_motion import SubjectMotion
from framescope.core import Finding

from .scale import Frame

Rates = tuple[float, float, float, float]


def classify(rates: Rates) -> tuple[str, str | None, bool]:
    x, y, z, rotation = rates
    speed = hypot(x, y)
    direction = None
    if speed >= 0.025:
        direction = (
            ("right" if x < 0 else "left") if abs(x) >= abs(y) else ("down" if y < 0 else "up")
        )
    if abs(z) >= max(0.065, speed * 0.6):
        mode = "push_in" if z > 0 else "pull_out"
    elif direction:
        mode = "horizontal" if abs(x) >= abs(y) else "vertical"
    elif abs(rotation) > 3:
        mode = "other"
    else:
        mode = "fixed"
    return mode, direction, speed >= 0.85 and mode in ("horizontal", "vertical")


def movements(frames: list[Frame], motion: SubjectMotion) -> Iterator[Finding]:
    follows = {(t, s.frame) for t, seq in motion.steps.items() for s in seq if s.following}
    rates: list[Rates | None] = []
    for i, (a, b) in enumerate(pairwise(frames)):
        _, _, (w, h), fit = motion.pairs[i + 1]
        if a.shot != b.shot or a.span.end_us != b.span.start_us or fit is None:
            rates.append(None)
            continue
        dx, dy, angle, scale, _, _ = fit
        dt = (b.span.start_us - a.span.start_us) / 1e6
        rates.append((dx / w / dt, dy / h / dt, log(scale) / dt, angle / dt))
    for i, r in enumerate(rates):
        a, b = frames[i], frames[i + 1]
        mode = "cut" if a.shot != b.shot else "unknown"
        direction = None
        whip = None
        follow = None
        window = []
        if r is not None:
            window = [i]
            for step in (-1, 1):
                for j in (i + step, i + 2 * step):
                    if (
                        not 0 <= j < len(rates)
                        or rates[j] is None
                        or abs(frames[j].span.start_us - a.span.start_us) > 120000
                    ):
                        break
                    window.append(j)
            values = [x for j in window if (x := rates[j]) is not None]
            x, y, z, rotation = (median(k) for k in zip(*values))
            smoothed = (x, y, z, rotation)
            mode, direction, fast = classify(smoothed)
            whip = fast and sum(classify(x)[2] for x in values) >= 2
            if a.track is not None and a.track == b.track:
                same = [j for j in window if frames[j].track == frames[j + 1].track == a.track]
                if len(same) >= 3:
                    follow = direction is not None and sum(
                        (a.track, frames[j + 1].index) in follows for j in same
                    ) >= 0.6 * len(same)
        yield Finding(
            topic="video.camera_motion.step",
            kind="inference",
            span=a.span,
            data={
                "frame": a.index,
                "next_frame": b.index,
                "shot": a.shot,
                "mode": mode,
                "direction": direction,
                "whip_candidate": whip,
                "follow_candidate": follow,
                "follow_track_id": a.track if follow else None,
                "window_pairs": len(window),
                "background_x_widths_s": r[0] if r else None,
                "background_y_heights_s": r[1] if r else None,
                "log_scale_s": r[2] if r else None,
                "rotation_deg_s": r[3] if r else None,
            },
        )
