from collections.abc import Iterator

import numpy as np

from framescope.core import Finding, TimeSpan
from framescope.pipeline import Image


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


class Shots:
    """RGB thumbnail differences with one frame of flash rejection."""

    provides_shots = True

    def __init__(self, cut: float = 0.23):
        if not 0 < cut <= 1:
            raise ValueError("Invalid cut threshold")
        self.cut = cut
        self.history: list[tuple[int, np.ndarray]] = []
        self.boundaries: list[tuple[int, str, float, int, int]] = []
        self.ramp: list[tuple[int, np.ndarray]] = []
        self.ramp_change = 0.0
        self.start = self.end = 0
        self.flash = False
        self.previous_delta: float | None = None

    def _close_ramp(self):
        run, self.ramp = self.ramp, []
        if len(run) < 4:
            return
        start, a = run[0]
        end, b = run[-1]
        change = self.ramp_change
        if change < 0.18:
            return
        if a.mean() < 0.06:
            label = "fade_in"
        elif b.mean() < 0.06:
            label = "fade_out"
        else:
            label = "gradual"
        boundary = run[len(run) // 2][0]
        self.boundaries.append((boundary, label, change, start, end))

    def _pair(self, following: np.ndarray | None):
        (t, a), (u, b) = self.history
        diff = _distance(a, b)
        previous, self.previous_delta = self.previous_delta, diff
        if self.flash:
            self.flash = False
            return
        # A lower-contrast edit can still be isolated between two stable
        # pairs. Reject global exposure shifts by centering each channel.
        isolated = (
            previous is not None
            and following is not None
            and diff >= 0.6 * self.cut
            and diff > 3 * max(previous, _distance(b, following))
            and _distance(a - a.mean(axis=(0, 1)), b - b.mean(axis=(0, 1))) > 0.5 * self.cut
        )
        if diff >= self.cut or isolated:
            self._close_ramp()
            if following is not None and _distance(a, following) < 0.05:
                self.flash = True
            else:
                self.boundaries.append((u, "hard_cut", diff, u, self.end))
        elif diff >= 0.003:
            if self.ramp:
                origin = self.ramp[0][1]
                # A gradual transition should move consistently away from its origin.
                change = _distance(origin, b)
                if change < self.ramp_change + 0.65 * diff:
                    self._close_ramp()
                else:
                    self.ramp_change = change
            if not self.ramp:
                self.ramp.append((t, a))
                self.ramp_change = diff
            self.ramp.append((u, b))
            if len(self.ramp) >= 120:
                self._close_ramp()
        else:
            self._close_ramp()

    def push(self, image: Image) -> None:
        thumb = image.thumbnail
        if not self.history:
            self.start = image.span.start_us
        if len(self.history) == 2:
            self._pair(thumb)
            self.history.pop(0)
        self.history.append((image.span.start_us, thumb))
        self.end = image.span.end_us

    def finish(self) -> Iterator[Finding]:
        if len(self.history) == 2:
            self._pair(None)
        self._close_ramp()
        start = self.start
        for point, label, score, left, right in self.boundaries:
            yield Finding(
                topic="video.shot",
                kind="inference",
                span=TimeSpan(start_us=start, end_us=point),
                data={},
            )
            yield Finding(
                topic="video.transition",
                kind="inference",
                span=TimeSpan(start_us=left, end_us=right),
                data={"type": label, "boundary_us": point, "rgb_change": round(score, 6)},
            )
            start = point
        yield Finding(
            topic="video.shot",
            kind="inference",
            span=TimeSpan(start_us=start, end_us=self.end),
            data={},
        )


class ShotSpans:
    """Follow the pipeline detector or use native detection when run independently."""

    def __init__(self):
        self.native = Shots()
        self.shared: list[TimeSpan] | None = None

    def bind_shots(self, spans: list[TimeSpan]) -> None:
        self.shared = spans

    def push(self, image: Image) -> None:
        if self.shared is None:
            self.native.push(image)

    def finish(self) -> list[TimeSpan]:
        if self.shared is not None:
            if not self.shared:
                raise ValueError("Missing shot timeline")
            return self.shared
        return [
            r.span
            for r in self.native.finish()
            if r.topic == "video.shot" and r.span is not None
        ]
