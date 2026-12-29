"""Motion of tracked mask centroids relative to the background at their location."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import atan2, cos, hypot, pi, radians, sin

import cv2
import numpy as np

from framescope.analyzers.video.camera.geometry import Transform, estimate, shared_estimate
from framescope.core import Finding, TimeSpan
from framescope.pipeline import Image

Point = tuple[float, float]


def displacement(point: Point, size: tuple[int, int], fit: Transform) -> Point:
    dx, dy, angle, scale, _, _ = fit
    x, y = point[0] - size[0] / 2, point[1] - size[1] / 2
    c, s = scale * cos(radians(angle)) - 1, scale * sin(radians(angle))
    return dx + c * x - s * y, dy + s * x + c * y


@dataclass(frozen=True)
class Step:
    track: int
    frame: int
    span: TimeSpan
    screen: Point
    background: Point | None
    velocity: Point | None
    acceleration: float | None
    turn: bool
    following: bool | None
    state: str

    @property
    def speed(self) -> float | None:
        return hypot(*self.velocity) if self.velocity is not None else None

    def report(self) -> Finding:
        direction = None
        if self.velocity is not None and self.state == "moving":
            x, y = self.velocity
            direction = (
                "right",
                "down_right",
                "down",
                "down_left",
                "left",
                "up_left",
                "up",
                "up_right",
            )[int((atan2(y, x) + pi / 8) % (2 * pi) / (pi / 4)) % 8]
        return Finding(
            topic="video.subject_motion.step",
            kind="inference",
            span=self.span,
            data={
                "track_id": self.track,
                "frame": self.frame,
                "screen_px_s": list(self.screen),
                "background_px_s": list(self.background) if self.background else None,
                "relative_px_s": list(self.velocity) if self.velocity else None,
                "speed_px_s": self.speed,
                "speed_change_px_s2": self.acceleration,
                "direction": direction,
                "turn_candidate": self.turn,
                "follow_candidate": self.following,
                "state": self.state,
            },
        )


def measure(
    track: int,
    frame: int,
    span: TimeSpan,
    a: Point,
    b: Point,
    size: tuple[int, int],
    fit: Transform | None,
    prior: Step | None,
) -> Step:
    dt = (span.end_us - span.start_us) / 1e6
    screen = ((b[0] - a[0]) / dt, (b[1] - a[1]) / dt)
    if fit is None:
        return Step(track, frame, span, screen, None, None, None, False, None, "unknown")
    dx, dy = displacement(a, size, fit)
    bg = dx / dt, dy / dt
    vel = screen[0] - bg[0], screen[1] - bg[1]
    speed = hypot(*vel)
    floor = max(0.02 * hypot(*size), 0.75 / dt)
    moving = speed >= floor
    accel = None
    turn = False
    if prior and prior.velocity and prior.span.end_us == span.start_us:
        accel = (speed - hypot(*prior.velocity)) * 2e6 / (span.end_us - prior.span.start_us)
        turn = (
            moving
            and prior.state == "moving"
            and sum(u * v for u, v in zip(vel, prior.velocity)) < 0
        )
    following = moving and hypot(*bg) >= floor and hypot(*screen) < 0.35 * speed
    return Step(
        track,
        frame,
        span,
        screen,
        bg,
        vel,
        accel,
        turn,
        following,
        "moving" if moving else "still",
    )


class SubjectMotion:
    def __init__(self, *, include_empty: bool = False):
        self.include_empty = include_empty
        self.mask: np.ndarray | None = None
        self.pairs: list[tuple[int, TimeSpan, tuple[int, int], Transform | None]] = []
        self.steps: dict[int, list[Step]] = {}

    def push(self, previous: Image | None, image: Image, masks: list[np.ndarray]) -> None:
        fit = None
        if (
            previous is not None
            and not image.discontinuous_from(previous)
            and self.mask is not None
        ):
            fit = estimate(previous.gray, image.gray, self.mask)
        elif (
            self.include_empty
            and previous is not None
            and not image.discontinuous_from(previous)
        ):
            fit = shared_estimate(previous, image)
        h, w = image.rgb.shape[:2]
        self.pairs.append((image.index, image.span, (w, h), fit))
        mask = np.full((h, w), 255, np.uint8)
        for m in masks:
            mask[m] = 0
        self.mask = cv2.erode(mask, np.ones((7, 7), np.uint8)) if masks else None

    def finish(self, links: list[list[int]], centers: list[list[Point]]) -> Iterator[Finding]:
        previous: dict[int, Point] = {}
        prior: dict[int, Step] = {}
        last_size = None
        last = None
        for (frame, span, size, fit), ids, points in zip(
            self.pairs, links, centers, strict=True
        ):
            current = {
                t: (x * size[0], y * size[1]) for t, (x, y) in zip(ids, points, strict=True)
            }
            if last is not None and last.end_us == span.start_us and size == last_size:
                for t, b in current.items():
                    if t in previous:
                        step = measure(t, frame, last, previous[t], b, size, fit, prior.get(t))
                        self.steps.setdefault(t, []).append(step)
                        prior[t] = step
            previous, last, last_size = current, span, size
        total = sum(map(len, self.steps.values()))
        yield Finding(
            topic="video.subject_motion",
            kind="inference",
            data={
                "pairs": total,
                "compensated": sum(
                    s.velocity is not None for seq in self.steps.values() for s in seq
                ),
            },
        )
        for track, seq in self.steps.items():
            for s in seq:
                yield s.report()
            start = 0
            for i, s in enumerate(seq):
                if (
                    i + 1 < len(seq)
                    and seq[i + 1].state == s.state
                    and s.span.end_us == seq[i + 1].span.start_us
                ):
                    continue
                run = seq[start : i + 1]
                peak = max(run, key=lambda x: x.speed or 0)
                yield Finding(
                    topic="video.subject_motion.interval",
                    kind="inference",
                    span=TimeSpan(start_us=run[0].span.start_us, end_us=s.span.end_us),
                    data={
                        "track_id": track,
                        "state": s.state,
                        "peak_px_s": peak.speed,
                        "peak_us": peak.span.start_us if peak.speed is not None else None,
                        "follow_candidate": len(run) >= 3
                        and sum(bool(x.following) for x in run) >= 0.7 * len(run),
                    },
                )
                start = i + 1
