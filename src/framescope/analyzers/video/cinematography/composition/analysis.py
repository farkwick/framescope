from collections.abc import Iterator
from dataclasses import dataclass
from math import hypot

import numpy as np
from pydantic import JsonValue

from framescope.analyzers.video.pose.analysis import Skeleton
from framescope.analyzers.video.subject_motion.analysis import Step
from framescope.core import Finding, TimeSpan
from framescope.pipeline import Image

from .balance import balance
from .dynamics import Point, intervals
from .framing import framing
from .layout import Subject, arrangement
from .rules import rules


@dataclass
class Frame:
    index: int
    span: TimeSpan
    items: list[Subject]
    primary: int | None
    rules: dict[str, JsonValue]
    balance: dict[str, JsonValue]


class Composition:
    def __init__(self):
        self.frames: list[Frame] = []

    def push(
        self, image: Image, items: list[Subject], masks: list[np.ndarray], response: np.ndarray
    ) -> None:
        occupied = np.zeros(image.rgb.shape[:2], bool)
        for mask in masks:
            occupied |= mask
        primary = max(range(len(items)), key=lambda i: items[i].prominence, default=None)
        center = items[primary].center if primary is not None else None
        self.frames.append(
            Frame(
                image.index,
                image.span,
                items,
                primary,
                rules(image.gray, response, occupied, items, primary),
                balance(response, occupied, center),
            )
        )

    def finish(
        self,
        links: list[list[int]],
        motion: dict[int, list[Step]],
        poses: dict[int, dict[int, Skeleton]],
        shots: dict[int, int],
    ) -> Iterator[Finding]:
        steps = {(s.track, s.frame): s for seq in motion.values() for s in seq}
        paths: dict[int, list[Point]] = {}
        count = 0
        previous = None
        for f, ids in zip(self.frames, links, strict=True):
            primary = ids[f.primary] if f.primary is not None else None
            shot = shots[primary] if primary is not None else None
            pattern = f.rules["candidates"]
            assert isinstance(pattern, list)
            entries: list[JsonValue] = []
            for idx, (t, item) in enumerate(zip(ids, f.items, strict=True)):
                info = framing(item, steps.get((t, f.index)), poses.get(t, {}).get(f.index))
                flags = []
                lead = info["lead_room"]
                if isinstance(lead, float) and lead < 0.10:
                    flags.append("short_lead")
                if info.get("near_edge_joints"):
                    flags.append("joint_at_edge")
                if info.get("outside_joints"):
                    flags.append("joint_outside")
                if info.get("headroom") == 0:
                    flags.append("head_at_edge")
                if t == primary and hypot(item.center[0] - 0.5, item.center[1] - 0.5) > 0.35:
                    flags.append("off_center")
                paths.setdefault(t, []).append(
                    Point(
                        f.index,
                        f.span,
                        item.center,
                        item.room,
                        lead if isinstance(lead, float) else None,
                        t == primary,
                        tuple(map(str, pattern)),
                        tuple(flags),
                    )
                )
                entries.append(
                    {
                        "track_id": t,
                        "instance": idx + 1,
                        **item.describe(),
                        **info,
                        "review_flags": [*flags],
                    }
                )
            if primary is not None:
                count += 1
            yield Finding(
                topic="video.composition.frame",
                kind="inference",
                span=f.span,
                data={
                    "frame": f.index,
                    "shot": shot,
                    "primary_track_id": primary,
                    "primary_changed": previous is not None
                    and primary is not None
                    and previous != primary
                    and shots[previous] == shot,
                    "layout": arrangement(f.items),
                    "subjects": entries,
                    "rules": f.rules,
                    "balance": f.balance,
                },
            )
            previous = primary
        reviews = 0
        for t, points in paths.items():
            for finding in intervals(t, points):
                reviews += int(finding.topic == "video.composition.review")
                yield finding
        yield Finding(
            topic="video.composition",
            kind="inference",
            data={
                "frames": len(self.frames),
                "with_subject": count,
                "tracks": len(paths),
                "reviews": reviews,
            },
        )
