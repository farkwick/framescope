"""Subject-relative scale estimates, with optional human framing evidence."""

from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass

from framescope.analyzers.video.pose.analysis import Skeleton
from framescope.core import Finding, TimeSpan

from .composition.layout import Subject

LEVELS = ("wide", "full", "medium", "close", "extreme_close")


@dataclass(frozen=True)
class Frame:
    index: int
    span: TimeSpan
    shot: int
    track: int | None
    item: Subject | None

    def same(self, other: "Frame") -> bool:
        return self.track is not None and (self.shot, self.track) == (other.shot, other.track)


def classify(s: Subject, pose: Skeleton | None) -> tuple[int, str]:
    x, y, r, b = s.bounds
    extent = max(r - x, b - y)
    if s.label == "person":
        if pose:
            j = pose.joints
            face = any(p.valid for p in j[:5])
            if face and all(p.valid for p in j[15:17]) and y > 0 and b < 1:
                return int(extent >= 0.3), "full_body"
            # Inter-eye distance is useful only for a visible, front-facing pair.
            if j[1].valid and j[2].valid:
                eyes = abs(j[1].x - j[2].x) / pose.size[1]
                if eyes >= 0.10:
                    return 4, "eye_span"
                if eyes >= 0.045:
                    return 3, "eye_span"
            if face and b >= 0.98 and all(p.valid for p in j[5:7]):
                if all(p.valid for p in j[11:13]):
                    return 2, "hip_visible"
                if abs(j[5].x - j[6].x) / pose.size[1] >= 0.35:
                    return 3, "shoulder_span"
        if extent < 0.3:
            return 0, "extent"
        if y > 0.01 and b < 0.99 and x > 0.01 and r < 0.99:
            return 1, "uncropped_extent"
    return bisect_right((0.30, 0.55, 0.77, 0.94), extent), "extent"


def scales(frames: list[Frame], poses: dict[int, dict[int, Skeleton]]) -> Iterator[Finding]:
    raw = [
        classify(f.item, poses.get(f.track, {}).get(f.index))
        if f.item and f.track is not None
        else (-1, "no_subject")
        for f in frames
    ]
    previous = None
    for i, f in enumerate(frames):
        level, basis = raw[i]

        linked = (
            i > 0 and f.same(frames[i - 1]) and frames[i - 1].span.end_us == f.span.start_us
        )
        if (
            linked
            and i + 1 < len(frames)
            and f.same(frames[i + 1])
            and f.span.end_us == frames[i + 1].span.start_us
            and raw[i - 1][0] == raw[i + 1][0]
        ):
            level = raw[i - 1][0]
        change = None
        if linked and previous is not None and level != previous:
            change = "tighter" if level > previous else "wider"
        s = f.item
        yield Finding(
            topic="video.shot_scale.frame",
            kind="inference",
            span=f.span,
            data={
                "frame": f.index,
                "shot": f.shot,
                "track_id": f.track,
                "label": s.label if s else None,
                "area_fraction": s.area if s else None,
                "bounds": [*s.bounds] if s else None,
                "basis": basis,
                "raw_scale": LEVELS[raw[i][0]] if s else None,
                "scale": LEVELS[level] if s else None,
                "change": change,
            },
        )
        previous = level
