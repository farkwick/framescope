from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import hypot

import numpy as np
from pydantic import JsonValue

from framescope.analyzers.video.shots.detector import ShotSpans
from framescope.core import Finding, TimeSpan
from framescope.pipeline import Image

from .association import Box, Observation, assign, cost, iou


@dataclass
class Track:
    number: int
    shot: int
    category: int
    last: Observation
    last_span: TimeSpan
    appearance: np.ndarray
    points: list[dict[str, JsonValue]] = field(default_factory=list)
    velocity: tuple[float, float] = (0.0, 0.0)
    missing: int | None = None
    overlap: bool = False
    gaps: int = 0
    start: int = 0

    def predict(self, now: int) -> Box:
        dt = (now - self.last_span.start_us) / 1e6
        x, y, w, h = self.last.box
        return (x + self.velocity[0] * dt, y + self.velocity[1] * dt, w, h)

    def update(
        self,
        obs: Observation,
        span: TimeSpan,
        frame: int,
        instance: int,
        match_cost: float | None,
    ) -> None:
        state = "new"
        speed = None
        if self.points:
            state = "recovered" if self.missing is not None else "matched"
            dt = (span.start_us - self.last_span.start_us) / 1e6
            x, y, w, h = obs.box
            u, v, s, t = self.last.box
            vx, vy = (x - u + (w - s) / 2) / dt, (y - v + (h - t) / 2) / dt
            alpha = 1.0 if len(self.points) == 1 else 0.55
            self.velocity = (
                alpha * vx + (1 - alpha) * self.velocity[0],
                alpha * vy + (1 - alpha) * self.velocity[1],
            )
            speed = hypot(vx, vy)
            mixed = 0.85 * self.appearance + 0.15 * obs.appearance
            self.appearance = mixed / max(1e-9, float(np.linalg.norm(mixed)))
        self.points.append(
            {
                "frame": frame,
                "time_us": span.start_us,
                "instance": instance,
                "center": [*obs.center],
                "box": [*obs.box],
                "state": state,
                "observed_category_id": obs.category,
                "match_cost": match_cost,
                "box_speed_norm_s": speed,
            }
        )
        self.last, self.last_span = obs, span
        self.missing = None
        self.overlap = False


class Tracker:
    """Associate sampled detections after shot boundaries have been finalized."""

    def __init__(self, *, max_gap_us: int = 800000):
        if max_gap_us < 0:
            raise ValueError("Negative track gap")
        self.max_gap_us = max_gap_us
        self.shots = ShotSpans()
        self.sample_shots: list[int] = []
        self.samples: list[tuple[int, TimeSpan, list[Observation]]] = []
        self.active: dict[int, Track] = {}
        self.finished: list[Finding] = []
        self.next_id = 1
        self.recovered = 0

    def push(self, image: Image, observations: list[Observation] | None) -> None:
        self.shots.push(image)
        if observations is not None:
            self.samples.append((image.index, image.span, observations))

    def _gap(self, t: Track, end: int, recovered: bool):
        if t.missing is None or end <= t.missing:
            return
        t.gaps += 1
        self.recovered += int(recovered)
        self.finished.append(
            Finding(
                topic="video.tracking.gap",
                kind="inference",
                span=TimeSpan(start_us=t.missing, end_us=end),
                data={
                    "track_id": t.number,
                    "recovered": recovered,
                    "occlusion_candidate": t.overlap,
                },
            )
        )

    def _end(self, t: Track, end: int, reason: str, labels: Mapping[int, str]):
        self._gap(t, end, False)
        self.finished.append(
            Finding(
                topic="video.tracking.track",
                kind="inference",
                span=TimeSpan(start_us=t.start, end_us=t.last_span.end_us),
                data={
                    "track_id": t.number,
                    "shot": t.shot,
                    "category_id": t.category,
                    "label": labels[t.category],
                    "observations": len(t.points),
                    "gap_count": t.gaps,
                    "end_reason": reason,
                    "trajectory": [*t.points],
                },
            )
        )
        del self.active[t.number]

    def _match(self, obs: list[Observation], now: int) -> dict[int, tuple[Track, float]]:
        matches = {}
        for category in sorted({o.category for o in obs}):
            tracks = [t for t in self.active.values() if t.category == category]
            if not tracks:
                continue
            indices = [j for j, o in enumerate(obs) if o.category == category]
            matrix = np.array(
                [
                    [
                        cost(
                            t.predict(now),
                            t.appearance,
                            obs[j],
                            (now - t.last_span.start_us) / 1e6,
                        )
                        for j in indices
                    ]
                    for t in tracks
                ]
            )
            for row, col in assign(matrix).items():
                matches[indices[col]] = tracks[row], float(matrix[row, col])
        return matches

    def _bridge(
        self,
        index: int,
        matches: dict[int, tuple[Track, float]],
        starts: list[int],
    ) -> None:
        """Bridge only isolated, weak class changes with unique two-sided support."""
        if index == 0 or index + 1 >= len(self.samples):
            return
        frame, span, obs = self.samples[index]
        prev_frame, prev_span, before = self.samples[index - 1]
        next_frame, next_span, after = self.samples[index + 1]
        if (
            prev_frame != frame - 1
            or next_frame != frame + 1
            or next_span.start_us - prev_span.start_us > 250_000
            or bisect_right(starts, span.start_us) != bisect_right(starts, next_span.start_us)
        ):
            return

        def supports(anchor: Observation, candidate: Observation) -> bool:
            return (
                iou(anchor.box, candidate.box) >= 0.55
                and float(anchor.appearance @ candidate.appearance) >= 0.85
            )

        taken = {t.number for t, _ in matches.values()}
        for j, current in enumerate(obs):
            if j in matches or current.score >= 0.75:
                continue
            left = [o for o in before if supports(current, o)]
            right = [o for o in after if supports(current, o)]
            if len(left) != 1 or len(right) != 1:
                continue
            a, b = left[0], right[0]
            if (
                a.category != b.category
                or a.category == current.category
                or min(a.score, b.score) < current.score + 0.1
                or any(
                    k != j and (supports(a, other) or supports(b, other))
                    for k, other in enumerate(obs)
                )
            ):
                continue
            for t in self.active.values():
                if (
                    t.number in taken
                    or t.last is not a
                    or t.category != a.category
                    or t.last_span != prev_span
                ):
                    continue
                now = span.start_us
                value = cost(
                    t.predict(now), t.appearance, current, (now - prev_span.start_us) / 1e6
                )
                if value < 0.4:
                    matches[j] = t, value
                    taken.add(t.number)
                break

    def finish(self, labels: Mapping[int, str]) -> tuple[list[list[int]], list[Finding]]:
        spans = self.shots.finish()
        starts = [s.start_us for s in spans]
        ids = []
        bridges = 0
        for index, (frame, span, obs) in enumerate(self.samples):
            now = span.start_us
            shot = bisect_right(starts, now)
            self.sample_shots.append(shot)
            for t in list(self.active.values()):
                deadline = t.last_span.end_us + self.max_gap_us
                if t.shot != shot:
                    self._end(t, starts[t.shot], "cut", labels)
                elif now > deadline:
                    self._end(t, deadline, "timeout", labels)
            matches = self._match(obs, now)
            if len(matches) < len(obs):
                count = len(matches)
                self._bridge(index, matches, starts)
                bridges += len(matches) - count
            seen = {t.number for t, _ in matches.values()}
            for t in self.active.values():
                if t.number not in seen:
                    if t.missing is None:
                        t.missing = now
                    t.overlap |= any(iou(t.predict(now), o.box) > 0.15 for o in obs)
            current = []
            for j, o in enumerate(obs):
                if j in matches:
                    t, score = matches[j]
                    self._gap(t, now, True)
                else:
                    score = None
                    t = Track(self.next_id, shot, o.category, o, span, o.appearance, start=now)
                    self.active[t.number] = t
                    self.next_id += 1
                t.update(o, span, frame, j + 1, score)
                current.append(t.number)
            ids.append(current)
        for t in list(self.active.values()):
            if t.shot < len(spans):
                self._end(t, starts[t.shot], "cut", labels)
            else:
                self._end(t, spans[-1].end_us, "end_of_stream", labels)
        summary = Finding(
            topic="video.tracking",
            kind="inference",
            data={
                "tracks": self.next_id - 1,
                "recoveries": self.recovered,
                "class_bridges": bridges,
                "max_gap_us": self.max_gap_us,
                "samples": len(self.samples),
            },
        )
        return ids, [summary, *self.finished]
