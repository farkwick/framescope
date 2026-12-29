"""Within-shot kinematic candidates, without assigning semantic action names."""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from math import hypot
from statistics import median

from framescope.analyzers.video.pose.analysis import Skeleton
from framescope.analyzers.video.subject_motion.analysis import Step
from framescope.core import Finding, TimeSpan


def articulation(a: Skeleton | None, b: Skeleton | None) -> float | None:
    """Second-fastest limb displacement around the torso to reject single-joint spikes."""
    if a is None or b is None or a.size != b.size or b.frame != a.frame + 1:
        return None
    dt = (b.span.start_us - a.span.start_us) / 1e6
    if dt <= 0:
        return None
    offsets = {
        i: (q.x - p.x, q.y - p.y)
        for i, (p, q) in enumerate(zip(a.joints, b.joints, strict=True))
        if p.valid and q.valid
    }
    core = [offsets[i] for i in (5, 6, 11, 12) if i in offsets]
    if len(core) < 3:
        return None
    dx = median(x for x, _ in core)
    dy = median(y for _, y in core)
    speeds = sorted(
        hypot(x - dx, y - dy) / dt
        for i, (x, y) in offsets.items()
        if i in (7, 8, 9, 10, 13, 14, 15, 16)
    )
    return speeds[-2] if len(speeds) >= 4 else None


@dataclass(frozen=True)
class Sample:
    step: Step
    energy: float
    limb: float | None
    saliency: float | None


def _events(seq: list[Sample]) -> Iterator[Finding]:
    if not seq:
        return
    track = seq[0].step.track
    values = [p.energy for p in seq]
    smooth = [
        (values[max(0, i - 1)] + 2 * x + values[min(len(seq) - 1, i + 1)]) / 4
        for i, x in enumerate(values)
    ]

    def span(i: int, j: int) -> TimeSpan:
        return TimeSpan(start_us=seq[i].step.span.start_us, end_us=seq[j].step.span.end_us)

    def phase(i: int, j: int, name: str) -> Finding:
        return Finding(
            topic="video.action.phase",
            kind="inference",
            span=span(i, j),
            data={"track_id": track, "phase": name},
        )

    def active(i: int) -> bool:
        s = seq[i].step.span
        return smooth[i] >= max(0.035, 0.0015e6 / (s.end_us - s.start_us))

    peaks: list[int] = []
    i = 0
    while i < len(seq):
        j = i
        while j + 1 < len(seq) and active(j + 1) == active(i):
            j += 1
        if not active(i):
            if i > 0 and j + 1 < len(seq):
                yield phase(i, j, "pause")
            elif j + 1 < len(seq):
                yield phase(i, j, "preparation_candidate")
            elif i > 0:
                yield phase(i, j, "settling_candidate")
            i = j + 1
            continue
        peak = max(range(i, j + 1), key=lambda k: smooth[k])
        yield Finding(
            topic="video.action.interval",
            kind="inference",
            span=span(i, j),
            data={
                "track_id": track,
                "peak_us": seq[peak].step.span.start_us,
                "peak_diagonals_s": smooth[peak],
                "open_start": i == 0,
                "open_end": j == len(seq) - 1,
            },
        )
        first = i
        prev = ""
        for k in range(i, j + 1):
            p = seq[k]
            delta = smooth[k] - smooth[k - 1] if k > 0 else 0.0
            limit = max(0.01, 0.12 * smooth[k])
            state = (
                "accelerating"
                if delta > limit
                else "decelerating"
                if delta < -limit
                else "sustained"
            )
            if prev and state != prev:
                yield phase(first, k - 1, prev)
                first = k
            prev = state
            local = i < k < j and smooth[k] > smooth[k - 1] and smooth[k] >= smooth[k + 1]
            is_peak = k == peak or local
            if is_peak or p.step.turn:
                if is_peak and (not peaks or p.step.span.start_us - peaks[-1] >= 150000):
                    peaks.append(p.step.span.start_us)
                yield Finding(
                    topic="video.action.moment",
                    kind="inference",
                    span=p.step.span,
                    data={
                        "track_id": track,
                        "frame": p.step.frame,
                        "peak": is_peak,
                        "turn": p.step.turn,
                        "energy_diagonals_s": smooth[k],
                        "limb_px_s": p.limb,
                        "speed_px_s": p.step.speed,
                        "saliency_share": p.saliency,
                        "impact_candidate": is_peak
                        and smooth[k] >= 0.25
                        and p.saliency is not None
                        and p.saliency >= 0.15,
                    },
                )
        yield phase(first, j, prev)
        i = j + 1
    if len(peaks) >= 4:
        gaps = [b - a for a, b in pairwise(peaks)]
        period = median(gaps)
        if max(abs(g - period) for g in gaps) <= 0.2 * period:
            yield Finding(
                topic="video.action.periodic",
                kind="inference",
                span=span(0, len(seq) - 1),
                data={"track_id": track, "period_us": round(period), "peak_count": len(peaks)},
            )


def analyze(
    steps: dict[int, list[Step]],
    poses: dict[int, dict[int, Skeleton]],
    sizes: dict[int, tuple[int, int]],
    shares: dict[tuple[int, int], float],
) -> Iterator[Finding]:
    intervals = moments = unknown = 0
    for track, sequence in steps.items():
        joints = poses.get(track, {})
        run: list[Sample] = []
        for step in sequence:
            speed = step.speed
            if speed is None or (run and step.span.start_us != run[-1].step.span.end_us):
                for event in _events(run):
                    intervals += int(event.topic == "video.action.interval")
                    moments += int(event.topic == "video.action.moment")
                    yield event
                run = []
            if speed is None:
                unknown += 1
                continue
            limb = articulation(joints.get(step.frame - 1), joints.get(step.frame))
            energy = max(speed, limb or 0.0) / hypot(*sizes[step.frame])
            run.append(Sample(step, energy, limb, shares.get((step.frame, track))))
        for event in _events(run):
            intervals += int(event.topic == "video.action.interval")
            moments += int(event.topic == "video.action.moment")
            yield event
    yield Finding(
        topic="video.action",
        kind="inference",
        data={
            "intervals": intervals,
            "moments": moments,
            "unknown_pairs": unknown,
            "pose_tracks": len(poses),
        },
    )
