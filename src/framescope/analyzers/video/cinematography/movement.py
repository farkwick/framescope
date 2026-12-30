"""Infer apparent camera motion from background motion, never across cuts."""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from math import hypot, log
from statistics import median

from framescope.analyzers.video.subject_motion import SubjectMotion
from framescope.core import Finding, TimeSpan

from .evidence import Rates, evidence
from .scale import Frame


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
        mode = "roll"
    else:
        mode = "fixed"
    return mode, direction, speed >= 0.85 and mode in ("horizontal", "vertical")


@dataclass(frozen=True)
class Components:
    mode: str
    direction: str | None
    scale: str | None
    roll: str | None

    @classmethod
    def from_rates(cls, rates: Rates, mode: str, direction: str | None) -> "Components":
        _, _, z, angle = rates
        scale = ("push_in" if z > 0 else "pull_out") if abs(z) >= 0.065 else None
        # Positive image rotation is clockwise, opposite the apparent camera roll.
        roll = ("counterclockwise" if angle > 0 else "clockwise") if abs(angle) > 3 else None
        return cls(mode, direction, scale, roll)


@dataclass
class Segment:
    first: Frame
    components: Components
    pairs: int = 0
    dx: float = 0
    dy: float = 0
    log_scale: float = 0
    angle: float = 0
    inliers: float = 0

    def add(self, rates: Rates, dt: float, inliers: float) -> None:
        self.pairs += 1
        self.dx += rates[0] * dt
        self.dy += rates[1] * dt
        self.log_scale += rates[2] * dt
        self.angle += rates[3] * dt
        self.inliers += inliers * dt

    def report(self, end: Frame) -> Finding:
        span = TimeSpan(start_us=self.first.span.start_us, end_us=end.span.start_us)
        seconds = (span.end_us - span.start_us) / 1e6
        return Finding(
            topic="video.camera_motion.segment",
            kind="inference",
            span=span,
            data={
                "shot": self.first.shot,
                "frame": self.first.index,
                "end_frame": end.index,
                "pairs": self.pairs,
                "mode": self.components.mode,
                "direction": self.components.direction,
                "scale_candidate": self.components.scale,
                "roll_candidate": self.components.roll,
                "mean_background_x_widths_s": self.dx / seconds,
                "mean_background_y_heights_s": self.dy / seconds,
                "mean_log_scale_s": self.log_scale / seconds,
                "mean_rotation_deg_s": self.angle / seconds,
                "mean_inlier_fraction": self.inliers / seconds,
            },
        )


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
    segment: Segment | None = None
    for i, r in enumerate(rates):
        a, b = frames[i], frames[i + 1]
        mode = "cut" if a.shot != b.shot else "unknown"
        components = None
        fit = motion.pairs[i + 1][3] if r is not None else None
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
            components = Components.from_rates(smoothed, mode, direction)
            whip = fast and sum(classify(x)[2] for x in values) >= 2
            if a.track is not None and a.track == b.track:
                same = [j for j in window if frames[j].track == frames[j + 1].track == a.track]
                if len(same) >= 3:
                    follow = direction is not None and sum(
                        (a.track, frames[j + 1].index) in follows for j in same
                    ) >= 0.6 * len(same)
        if segment is not None and segment.components != components:
            yield segment.report(a)
            segment = None
        if components is not None and r is not None and fit is not None:
            if segment is None:
                segment = Segment(a, components)
            segment.add(r, (b.span.start_us - a.span.start_us) / 1e6, fit[4])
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
                "scale_candidate": components.scale if components else None,
                "roll_candidate": components.roll if components else None,
                "inlier_fraction": fit[4] if fit else None,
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
    if segment is not None:
        yield segment.report(frames[-1])
    yield from evidence(frames, rates, motion)
