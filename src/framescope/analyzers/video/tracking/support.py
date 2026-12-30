"""Check sub-threshold detections only inside finalized, same-ID gaps."""

from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from typing import NamedTuple

from framescope.core import Finding, TimeSpan

from .association import Box, Observation, iou


class _Proposal(NamedTuple):
    track_id: int
    candidate: int
    left_frame: int
    right_frame: int
    overlap: float


def _select(
    predicted: Box,
    start: Observation,
    end: Observation,
    candidates: list[Observation],
    strong: list[Observation],
) -> tuple[int, float] | None:
    viable: list[tuple[int, float]] = []
    for j, candidate in enumerate(candidates):
        if candidate.category != start.category:
            continue
        overlap = iou(predicted, candidate.box)
        if (
            overlap < 0.5
            or min(float(candidate.appearance @ anchor.appearance) for anchor in (start, end))
            < 0.65
        ):
            continue
        if any(
            o.category == candidate.category and iou(o.box, candidate.box) >= 0.5
            for o in strong
        ):
            continue
        viable.append((j, overlap))
    if not viable:
        return None

    # Consolidate redundant queries only if they describe the same box.
    def rank(pair: tuple[int, float]) -> float:
        return pair[1] + 0.5 * candidates[pair[0]].score

    best, value = max(viable, key=rank)
    if all(
        iou(candidates[best].box, candidates[j].box) >= 0.45
        for j, v in viable
        if rank((j, v)) >= rank((best, value)) - 0.15
    ):
        return best, value
    return None


def support_events(
    samples: list[tuple[int, TimeSpan, list[Observation]]],
    links: list[list[int]],
    weak: dict[int, list[Observation]],
    labels: Mapping[int, str],
) -> Iterator[Finding]:
    if not weak:
        return
    # Track IDs never cross a finalized shot boundary or a tracker timeout.
    confirmed = Counter(
        (tid, item.category)
        for (_, _, items), ids in zip(samples, links, strict=True)
        for item, tid in zip(items, ids, strict=True)
        if item.score >= 0.7
    )
    seen: dict[int, tuple[int, Observation]] = {}
    proposals: dict[int, list[_Proposal]] = defaultdict(list)
    for right, ids in enumerate(links):
        frame, span, items = samples[right]
        for tid, end in zip(ids, items, strict=True):
            previous = seen.get(tid)
            seen[tid] = right, end
            if previous is None:
                continue
            left, start = previous
            first, before, _ = samples[left]
            duration = span.start_us - before.start_us
            if (
                right == left + 1
                or frame - first != right - left
                or not 0 < duration <= 600_000
                or start.category != end.category
                or confirmed[tid, end.category] < 4
            ):
                continue
            for k in range(left + 1, right):
                index, time, strong = samples[k]
                if index not in weak:
                    continue
                ratio = (time.start_us - before.start_us) / duration
                # The interpolated box is only a gate. Never publish it as a detection.
                x, y, w, h = (
                    a + ratio * (b - a) for a, b in zip(start.box, end.box, strict=True)
                )
                predicted: Box = x, y, w, h
                choice = _select(predicted, start, end, weak[index], strong)
                if choice is not None:
                    best, value = choice
                    proposals[k].append(_Proposal(tid, best, first, frame, value))

    accepted: dict[tuple[int, int], tuple[Finding, int]] = {}
    attached: set[tuple[int, int]] = set()
    for k in sorted(proposals):
        index, time, _ = samples[k]
        choices = proposals[k]
        candidates = Counter(p.candidate for p in choices)
        for tid, j, first, frame, overlap in choices:
            if candidates[j] != 1:
                continue
            item = weak[index][j]
            event = Finding(
                topic="video.tracking.support",
                kind="inference",
                span=time,
                data={
                    "frame": index,
                    "track_id": tid,
                    "category_id": item.category,
                    "label": labels[item.category],
                    "box": [*item.box],
                    "score": item.score,
                    "anchor_frames": [first, frame],
                    "predicted_iou": overlap,
                },
            )

            accepted[tid, index] = event, frame
            if index == first + 1 or (tid, index - 1) in attached:
                attached.add((tid, index))
    # Also extend backwards. Do not create isolated fragments within a gap.
    for key, (_, frame) in reversed(accepted.items()):
        tid, index = key
        if index + 1 == frame or (tid, index + 1) in attached:
            attached.add(key)
    for key, (event, _) in accepted.items():
        if key in attached:
            yield event
