from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
from pydantic import JsonValue

from framescope.analyzers.video.action import analyze as analyze_actions
from framescope.analyzers.video.pose import Pose
from framescope.analyzers.video.subject_motion import SubjectMotion
from framescope.analyzers.video.tracking import Tracker
from framescope.analyzers.video.tracking.association import Observation, describe
from framescope.analyzers.video.tracking.support import support_events
from framescope.core import Finding, TimeSpan
from framescope.infrastructure.models import Session
from framescope.media.sampling import SampleClock
from framescope.pipeline import Image

from .model import LABELS, MODEL_KEY, Instance, detect
from .refinement import refine_sparse


def contours(mask: np.ndarray) -> list[JsonValue]:
    h, w = mask.shape
    lines, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    result: list[JsonValue] = []
    for line in sorted(lines, key=cv2.contourArea, reverse=True):
        points = cv2.approxPolyDP(line, max(0.5, cv2.arcLength(line, True) * 0.004), True)
        if len(points) >= 3:
            result.append(
                [[(float(x) + 0.5) / w, (float(y) + 0.5) / h] for x, y in points[:, 0]]
            )
    return result


def _save(path: Path, mask: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", mask.astype(np.uint8) * 255)
    if not ok:
        raise RuntimeError("Failed to encode instance mask")
    with path.open("xb") as stream:
        stream.write(encoded.tobytes())


def _classification(instance: Instance, details: bool) -> dict[str, JsonValue]:
    """Preserve the detection evidence independently of later track assignment."""
    data: dict[str, JsonValue] = {}
    uncertain = instance.score < 0.65
    if instance.alternative is not None:
        alternative, confidence = instance.alternative
        margin = instance.score - confidence
        uncertain |= margin < 0.15
        if uncertain or details:
            data["alternative_label"] = LABELS[alternative]
            data["alternative_score"] = confidence
            data["score_margin"] = margin
    data["class_review"] = uncertain
    return data


class Objects:
    """Instance numbers are local to a sampled frame, with independent binary masks."""

    def __init__(
        self,
        session: Session,
        *,
        interval_us: int | None = None,
        threshold: float = 0.5,
        directory: Path | None = None,
        details: bool = False,
        track: bool = False,
        track_support: bool = False,
        subject_motion: bool = False,
        action: bool = False,
        pose_session: Session | None = None,
        refine_masks: bool = False,
        max_gap_us: int = 800000,
    ):
        self.action = action
        subject_motion = subject_motion or action
        self.track_support = track_support
        self.weak: dict[int, list[Observation]] = {}
        track = track or track_support or subject_motion or pose_session is not None
        self.pose = Pose(pose_session) if pose_session is not None else None
        if subject_motion and interval_us:
            raise ValueError("Subject motion requires every frame")
        self.motion = SubjectMotion() if subject_motion else None
        if interval_us is None:
            interval_us = 0 if track else 500000
        if interval_us < 0 or not 0 < threshold < 1:
            raise ValueError("Invalid object analysis interval or score threshold")
        self.session = session
        self.interval = interval_us
        self.threshold = threshold
        self.directory = directory
        self.details = details
        self.refine_masks = refine_masks
        self.attempts = self.refined = 0
        self.tracker = Tracker(max_gap_us=max_gap_us) if track else None
        self.previous: Image | None = None
        self.clock = SampleClock(interval_us)
        self.events: list[Finding] = []
        self.count = 0
        self.categories: set[str] = set()

    def bind_shots(self, spans: list[TimeSpan]) -> None:
        if self.tracker is not None:
            self.tracker.shots.bind_shots(spans)

    def push(self, image: Image) -> None:
        prev, self.previous = self.previous, image
        start = image.span.start_us
        if not self.clock.due(start, reset=prev is not None and image.discontinuous_from(prev)):
            if self.tracker:
                self.tracker.push(image, None)
            return
        floor = min(0.1, self.threshold) if self.track_support else self.threshold
        found = detect(self.session, image.rgb, floor)
        if floor < self.threshold:
            weak = [
                describe(image.rgb, d.mask, d.category, d.box, d.score)
                for d in found
                if d.score < self.threshold
            ]
            if weak:
                self.weak[image.index] = weak
            found = [d for d in found if d.score >= self.threshold]
        if self.refine_masks:
            self.attempts += refine_sparse(self.session, image.rgb, found, self.threshold)
        if self.motion:
            self.motion.push(prev, image, [o.mask for o in found])
        if self.pose:
            self.pose.push(
                image, {i: d.box for i, d in enumerate(found) if LABELS[d.category] == "person"}
            )
        observations = []
        if self.tracker:
            observations = [
                describe(image.rgb, d.mask, d.category, d.box, d.score) for d in found
            ]
            self.tracker.push(image, observations)
        h, w = image.rgb.shape[:2]
        if self.directory is not None and not self.events:
            self.directory.mkdir(parents=True, exist_ok=False)
        entries: list[JsonValue] = []
        ranks = []
        for number, instance in enumerate(found, 1):
            mask = instance.mask
            area = float(mask.mean())
            ranks.append(area)
            if observations:
                cx, cy = observations[number - 1].center
            else:
                m = cv2.moments(mask.view(np.uint8))
                cx = (m["m10"] / m["m00"] + 0.5) / w
                cy = (m["m01"] / m["m00"] + 0.5) / h
            name = LABELS[instance.category]
            self.categories.add(name)
            data: dict[str, JsonValue] = {
                "instance": number,
                "category_id": instance.category,
                "label": name,
                "score": instance.score,
                "box": [*instance.box],
                "area_fraction": area,
                "center": [cx, cy],
                "touches_border": bool(
                    mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
                ),
            }
            if instance.refinement_iou is not None:
                self.refined += 1
                data["mask_refinement"] = {
                    "agreement_iou": instance.refinement_iou,
                    "crop_score": instance.refinement_score,
                }
            data.update(_classification(instance, self.details))
            if self.details:
                data["contours"] = contours(mask)
            if self.directory is not None:
                filename = f"{image.index:08d}-{number:03d}.png"
                _save(self.directory / filename, mask)
                data["mask"] = filename
            entries.append(data)
        self.count += len(entries)
        self.events.append(
            Finding(
                topic="video.objects.frame",
                kind="inference",
                span=image.span,
                data={
                    "frame": image.index,
                    "width": w,
                    "height": h,
                    "instances": entries,
                    "primary_candidate": int(np.argmax(ranks)) + 1 if ranks else None,
                },
            )
        )

    def finish(self) -> Iterator[Finding]:
        yield Finding(
            topic="video.objects",
            kind="inference",
            data={
                "model": MODEL_KEY,
                "device": self.session.device,
                "threshold": self.threshold,
                "refine_masks": self.refine_masks,
                "refinement_attempts": self.attempts,
                "refined_masks": self.refined,
                "interval_us": self.interval,
                "samples": len(self.events),
                "instance_count": self.count,
                "categories": [*sorted(self.categories)],
            },
        )
        if self.tracker is None:
            yield from self.events
            return
        links, reports = self.tracker.finish(LABELS)
        track_labels = {
            r.data["track_id"]: r.data["label"]
            for r in reports
            if r.topic == "video.tracking.track" and isinstance(r.data["track_id"], int)
        }
        for event, ids in zip(self.events, links, strict=True):
            items = event.data["instances"]
            assert isinstance(items, list)
            linked: list[JsonValue] = []
            for entry, number in zip(items, ids, strict=True):
                assert isinstance(entry, dict)
                label = track_labels[number]
                conflict = entry["label"] != label
                linked.append(
                    {
                        **entry,
                        "track_id": number,
                        "track_label": label,
                        "class_review": conflict or entry["class_review"],
                        "class_source": "temporal" if conflict else "detector",
                        "suggested_label": label
                        if conflict or not entry["class_review"]
                        else None,
                    }
                )
            primary = event.data["primary_candidate"]
            yield Finding(
                topic=event.topic,
                kind=event.kind,
                span=event.span,
                data={
                    **event.data,
                    "instances": linked,
                    "primary_track_id": ids[primary - 1] if isinstance(primary, int) else None,
                },
            )
        yield from reports
        if self.track_support:
            yield from support_events(self.tracker.samples, links, self.weak, LABELS)
        if self.pose:
            yield from self.pose.finish(links)
        if self.motion:
            centers = [[o.center for o in obs] for _, _, obs in self.tracker.samples]
            yield from self.motion.finish(links, centers)
            if self.action:
                sizes = {frame: size for frame, _, size, _ in self.motion.pairs}
                yield from analyze_actions(
                    self.motion.steps, self.pose.tracks if self.pose else {}, sizes
                )
