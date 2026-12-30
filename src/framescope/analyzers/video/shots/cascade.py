"""TransNetV2 boundaries with selective, window-aligned AutoShot verification."""

from bisect import bisect_left
from collections.abc import Callable, Iterator
from typing import Any

from framescope.core import Finding

from .consensus import boundaries
from .external import AutoShots, TransNetShots

Cut = tuple[int, int, int, float | None]


def needs_review(scores: list[tuple[float, float]]) -> bool:
    return sum(many >= 0.10 for _, many in scores) >= 2 or any(
        0.18 <= single <= 0.5 for single, _ in scores
    )


def refine(
    primary: list[Cut], trans: list[tuple[float, float]], auto: list[tuple[float, float]]
) -> list[Cut]:
    """Keep primary frame locations; do not bridge adjacent edits."""
    ends = [r for _, _, r, _ in primary]
    updated = primary.copy()
    extra = []
    for point, left, right, confidence in boundaries(auto, trans):
        if not any(a or b for a, b in auto[max(0, left - 1) : right + 1]):
            continue
        j = bisect_left(ends, left - 2)
        if j < len(primary) and primary[j][1] <= right + 2:
            p, l, r, score = primary[j]
            if (
                l != r
                and left < right
                and left <= p <= right
                and (j + 1 == len(primary) or primary[j + 1][1] > right + 2)
            ):
                updated[j] = (p, min(l, left), max(r, right), score)
            continue
        if left == right:
            if point and auto[point - 1][0] >= 0.90 and trans[point - 1][0] >= 0.18:
                extra.append((point, left, right, confidence))
        else:
            # Corroboration must come from the same local edit, not a distant peak.
            start, stop = max(left, point - 4), min(right + 1, point + 5)
            if (
                max(x[0] for x in trans[start:stop]) < 0.18
                or max(x[1] for x in auto[start:stop]) < 0.7
            ):
                continue
            extra.append((point, left, right, confidence))
    ordered = sorted(updated + extra)
    # Allow weaker shoulders on existing ramps without moving the shot split.
    for i, (point, left, right, score) in enumerate(ordered):
        if left == right:
            continue
        lo = max(left - 5, ordered[i - 1][2] + 1 if i else 0)
        hi = min(right + 5, ordered[i + 1][1] - 1 if i + 1 < len(ordered) else len(trans) - 1)
        while left > lo and trans[left - 1][1] + auto[left - 1][1] >= 0.20:
            left -= 1
        while right < hi and trans[right + 1][1] + auto[right + 1][1] >= 0.20:
            right += 1
        ordered[i] = (point, left, right, score)
    return ordered


class CascadeShots(TransNetShots):
    name = "cascade"

    def __init__(self, trans: Any, load_auto: Callable[[], Any]):
        super().__init__(trans)
        self.load_auto = load_auto
        self.review = AutoShots(None)
        self.reviewed_windows = 0

    def _window(self, count: int):
        batch = self.buffer.copy()
        super()._window(count)
        if needs_review(self.scores[-count:]) and not self.quiet_window(batch):
            if self.review.session is None:
                self.review.session = self.load_auto()
            self.review.buffer = batch
            self.review._window(count)
            self.review.buffer.clear()
            self.reviewed_windows += 1
        else:
            self.review.scores.extend([(0.0, 0.0)] * count)
            self.skipped_windows += 1

    def finish(self) -> Iterator[Finding]:
        self._flush_scores()
        original = self._cuts()
        primary = {self.times[p]: (l, r) for p, l, r, _ in original}
        cuts = refine(original, self.scores, self.review.scores)
        for row in self._events(cuts):
            if row.topic == "video.transition" and row.span is not None:
                point = row.data["boundary_us"]
                assert isinstance(point, int)
                source = "transnetv2" if point in primary else "joint"
                data = {**row.data, "source_detector": source}
                if point in primary and row.data["type"] == "gradual":
                    left, right = primary[point]
                    data["span_refined"] = (
                        self.times[left] != row.span.start_us
                        or self.times[right] != row.span.end_us
                    )
                row = row.model_copy(update={"data": data})
            yield row
