"""Select additional timestamps using tracked subjects, without inferring actions."""

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise

from pydantic import JsonValue

from framescope.core import TimeSpan


@dataclass(frozen=True)
class Observation:
    span: TimeSpan
    primary: int | None
    centers: dict[int, tuple[float, float]]


def observation(span: TimeSpan, data: dict[str, JsonValue]) -> Observation:
    centers = {}
    items = data.get("instances")
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            track = item.get("track_id")
            xy = item.get("center")
            if isinstance(track, int) and isinstance(xy, list) and len(xy) == 2:
                x, y = xy
                if isinstance(x, (float, int)) and isinstance(y, (float, int)):
                    centers[track] = (float(x), float(y))
    primary = data.get("primary_track_id")
    return Observation(span, primary if isinstance(primary, int) else None, centers)


def select(frames: list[Observation]) -> dict[int, str]:
    """At most four additional images per window, plus two verification reserves."""
    n = len(frames)
    if n < 4:
        return {}
    times = [f.span.start_us for f in frames]
    counts = Counter(f.primary for f in frames if f.primary is not None)
    tracks = defaultdict(list)
    for i, f in enumerate(frames):
        for track in f.centers:
            if counts[track] >= max(2, n * 0.08):
                tracks[track].append(i)
    choices: dict[int, tuple[float, str]] = {}

    def offer(i: int, score: float, reason: str) -> None:
        if 0 < i < n - 1 and score > choices.get(i, (0, ""))[0]:
            choices[i] = (score, reason)

    for i in range(1, n):
        if frames[i - 1].centers and not frames[i].centers:
            offer(i, 9, "track_gap")
        if not frames[i - 1].centers and frames[i].centers:
            offer(i, 8, "detection_return")
    for track, indices in tracks.items():
        turns = [(0.0, 0), (0.0, 0)]
        for a, b in pairwise(indices):
            if b > a + 1:
                empty = next((j for j in range(a + 1, b) if not frames[j].centers), None)
                priority = 6 if empty is not None else 2
                offer(empty if empty is not None else (a + b) // 2, priority + 0.5, "track_gap")
                offer(b, priority, "reappearance")
        # Look for a change of direction in a continuous local path.
        for i in indices:
            a = bisect_left(times, times[i] - 350000)
            b = bisect_left(times, times[i] + 350000) - 1
            if a >= i or b <= i or any(track not in frames[j].centers for j in range(a, b + 1)):
                continue
            for k in (0, 1):
                x = frames[i].centers[track][k]
                before = x - frames[a].centers[track][k]
                after = frames[b].centers[track][k] - x
                strength = min(abs(before), abs(after))
                if before * after < 0 and strength > turns[k][0]:
                    turns[k] = (strength, i)
        for highest, apex in turns:
            if highest >= 0.035:
                offer(apex, 4 + highest, "trajectory_turn")
    selected = {
        times[i]: choices[i][1] for i in sorted(choices, key=lambda i: -choices[i][0])[:4]
    }
    for fraction in (1, 2):
        target = times[0] + (frames[-1].span.end_us - times[0]) * fraction // 3
        i = min(n - 2, max(1, bisect_left(times, target)))
        selected.setdefault(times[i], "reserve")
    return selected


def plan(frames: list[Observation], shots: list[TimeSpan], limit_us: int) -> dict[int, str]:
    selected = {}
    batch: list[Observation] = []
    shot = 0
    for f in frames:
        if batch and (
            f.span.start_us >= shots[shot].end_us
            or f.span.start_us - batch[0].span.start_us >= limit_us
        ):
            selected.update(select(batch))
            batch = []
        while shot < len(shots) and f.span.start_us >= shots[shot].end_us:
            shot += 1
        if shot == len(shots):
            break
        batch.append(f)
    selected.update(select(batch))
    return selected
