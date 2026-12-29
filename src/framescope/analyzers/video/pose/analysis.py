from collections.abc import Iterator
from dataclasses import dataclass
from math import atan2, degrees, hypot

from pydantic import JsonValue

from framescope.core import Finding, TimeSpan
from framescope.infrastructure.models import Session
from framescope.pipeline import Image

from .model import MIN_SCORE, MODEL_KEY, NAMES, Joint, infer


def angle(a: Joint, b: Joint, c: Joint) -> float | None:
    x, y = a.x - b.x, a.y - b.y
    u, v = c.x - b.x, c.y - b.y
    if not (a.valid and b.valid and c.valid) or min(hypot(x, y), hypot(u, v)) < 1:
        return None
    return degrees(atan2(abs(x * v - y * u), x * u + y * v))


@dataclass(frozen=True)
class Skeleton:
    frame: int
    span: TimeSpan
    size: tuple[int, int]
    joints: tuple[Joint, ...]

    def report(self, track: int, instance: int) -> Finding:
        w, h = self.size
        j = self.joints
        points: dict[str, JsonValue] = {}
        for name, p in zip(NAMES, j, strict=True):
            points[name] = {
                "xy": [p.x / w, p.y / h] if p.valid else None,
                "score": p.score,
                "status": p.status,
            }
        angles: dict[str, JsonValue] = {}
        for name, idx in (("elbow", 5), ("knee", 11), ("hip", 5)):
            for offset, side in enumerate(("left", "right")):
                a = idx + offset
                b = a + (6 if name == "hip" else 2)
                angles[side + "_" + name] = angle(j[a], j[b], j[b + 2])
        center: list[JsonValue] | None = None
        orientation = None
        if all(j[k].valid for k in (5, 6, 11, 12)):
            center = [
                sum(j[k].x for k in (5, 6, 11, 12)) / (4 * w),
                sum(j[k].y for k in (5, 6, 11, 12)) / (4 * h),
            ]
            shoulders = j[5].x - j[6].x
            hips = j[11].x - j[12].x
            length = hypot(j[5].x - j[11].x, j[5].y - j[11].y)
            if abs(shoulders) < 0.3 * length:
                orientation = "side"
            elif shoulders * hips > 0:
                orientation = "front" if shoulders > 0 else "back"
        return Finding(
            topic="video.pose.person",
            kind="inference",
            span=self.span,
            data={
                "frame": self.frame,
                "track_id": track,
                "instance": instance,
                "keypoints": points,
                "usable": sum(p.valid for p in j),
                "torso_center": center,
                "orientation_candidate": orientation,
                "angles_deg": angles,
            },
        )


class Pose:
    def __init__(self, session: Session):
        self.session = session
        self.samples: list[dict[int, Skeleton]] = []
        self.tracks: dict[int, dict[int, Skeleton]] = {}

    def push(self, image: Image, persons: dict[int, tuple[float, float, float, float]]) -> None:
        h, w = image.rgb.shape[:2]
        self.samples.append(
            {
                index: Skeleton(
                    image.index, image.span, (w, h), infer(self.session, image.rgb, box)
                )
                for index, box in persons.items()
            }
        )

    def finish(self, links: list[list[int]]) -> Iterator[Finding]:
        count = usable = 0
        for ids, people in zip(links, self.samples, strict=True):
            for index, skeleton in people.items():
                track = ids[index]
                self.tracks.setdefault(track, {})[skeleton.frame] = skeleton
                yield skeleton.report(track, index + 1)
                count += 1
                usable += sum(j.valid for j in skeleton.joints)
        yield Finding(
            topic="video.pose",
            kind="inference",
            data={
                "model": MODEL_KEY,
                "device": self.session.device,
                "threshold": MIN_SCORE,
                "persons": count,
                "tracks": len(self.tracks),
                "usable_keypoints": usable,
            },
        )
