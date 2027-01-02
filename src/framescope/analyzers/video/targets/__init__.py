"""Single-target analysis on the source presentation timeline."""

from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np
from pydantic import JsonValue

from framescope.analyzers.video.objects import detect
from framescope.analyzers.video.objects.refinement import refine_sparse
from framescope.analyzers.video.shots import Shots
from framescope.core import Finding
from framescope.infrastructure.models import Session
from framescope.media import VideoReader
from framescope.media.timeline import timeline
from framescope.pipeline import VideoAnalysis

from .ground import Grounder
from .match import Appearance, associate, describe
from .recovery import Anchor
from .segment import segment
from .tracking import Box, advance, aligned, bounds

Locate = Callable[[np.ndarray, str], list[Box]]


class Target:
    name = "video.target"
    version = "3"

    def __init__(
        self,
        *,
        query: str = "",
        locate: Locate | None = None,
        box: Box | None = None,
        start_frame: int = 0,
        retry_ms: int = 500,
        directory: Path | None = None,
        detector: Session | None = None,
        refine_masks: bool = False,
        link_shots: bool = False,
    ):
        self.query = query.strip()
        if self.query and locate is None:
            raise ValueError("A text query requires a locator")
        if not self.query and box is None:
            raise ValueError("Specify --query or --box")
        if box is not None:
            x, y, right, bottom = box
            if not (0 <= x < right <= 1 and 0 <= y < bottom <= 1):
                raise ValueError("Expected normalized --box LEFT TOP RIGHT BOTTOM")
        if start_frame < 0 or retry_ms < 0:
            raise ValueError("Frame and retry interval must be nonnegative")
        self.locate = locate
        self.box = box
        self.start = start_frame
        self.retry_us = retry_ms * 1000
        self.directory = directory
        self.detector = detector
        if refine_masks and detector is None:
            raise ValueError("--refine-masks requires --objects")
        self.refine_masks = refine_masks
        self.link_shots = link_shots

    def analyze(self, source: Path) -> Iterator[Finding]:
        # Finalize shot boundaries first, including one-frame flash rejection.
        shots = [
            f.span
            for f in VideoAnalysis(Shots).analyze(source)
            if f.topic == "video.shot" and f.span is not None
        ]
        shot = 0
        reference: Appearance | None = None
        anchor: Anchor | None = None
        category = None
        previous = mask = None
        track = 0
        retry_at = shots[0].start_us
        last_seen_shot = -1
        started = False
        for index, item in enumerate(timeline(VideoReader(source).frames())):
            if index < self.start:
                continue
            now = item.span.start_us
            while now >= shots[shot].end_us:
                if reference is not None and not self.link_shots:
                    return
                shot += 1
                previous = mask = None
                anchor = None
                retry_at = now
            if not started:
                started = True
                if self.directory is not None:
                    self.directory.mkdir(parents=True, exist_ok=False)
                yield Finding(
                    topic="video.target.request",
                    kind="observation",
                    data={
                        "query": self.query,
                        "timeline_start_us": shots[0].start_us,
                        "link_shots": self.link_shots,
                        "objects": self.detector is not None,
                        "refine_masks": self.refine_masks,
                        "box_xyxy": list(self.box) if self.box else None,
                        "start_frame": index,
                        "retry_ms": self.retry_us // 1000,
                        "coordinate_space": "normalized_decoded_rgb",
                        "mask_dir": str(self.directory) if self.directory else None,
                    },
                )
            rgb = np.asarray(item.frame.to_ndarray(format="rgb24"), dtype=np.uint8)
            objects = detect(self.detector, rgb) if self.detector is not None else []
            if category is not None:
                objects = [o for o in objects if o.category == category]
            h, w = rgb.shape[:2]
            data: dict[str, JsonValue] = {
                "frame": index,
                "shot": shot,
                "width": w,
                "height": h,
                "state": "lost" if reference is not None else "unresolved",
            }
            if previous is not None and mask is not None:
                mask = advance(previous, rgb, mask, objects)
                if mask is None:
                    retry_at = now
                else:
                    data["state"] = "tracked"
            if mask is None and anchor is not None:
                nearby = anchor.recover(now, rgb, objects)
                if (
                    nearby is None
                    and self.refine_masks
                    and self.detector is not None
                    and not objects
                ):
                    nearby = anchor.search_crop(now, rgb, self.detector)
                    if nearby is not None:
                        objects = [nearby]
                        data["crop_recovery"] = True
                if nearby is not None:
                    mask = nearby.mask
                    if previous is None:
                        track += 1
                    data["state"] = "recovered" if previous is None else "tracked"
                    data["local_recovery"] = True
            if mask is None and now >= retry_at:
                seed = self.box if index == self.start else None
                checks: list[dict[str, JsonValue]] = []
                if seed is not None:
                    boxes = [seed]
                elif self.query and isinstance(self.locate, Grounder) and self.locate.refine:
                    boxes, checks = self.locate.locate_with_evidence(rgb, self.query)
                    data["location_checks"] = [*checks]
                elif self.query and self.locate is not None:
                    boxes = self.locate(rgb, self.query)
                else:
                    boxes = [bounds(obj.mask) for obj in objects] if reference else []
                retry_at = now + self.retry_us
                data["candidates_xyxy"] = [[*b] for b in boxes]
                if reference is None and (
                    len(boxes) > 1 or any(c["status"] == "ambiguous" for c in checks)
                ):
                    data["state"] = "ambiguous"
                elif checks and all(c["status"] in ("failed", "unconfirmed") for c in checks):
                    data["state"] = "unconfirmed"
                elif boxes:
                    masks = []
                    for b in boxes:
                        matched = aligned(b, objects)
                        masks.append(segment(rgb, b) if matched is None else matched)
                    valid = [
                        i
                        for i, m in enumerate(masks)
                        if m.any()
                        and (not checks or checks[i]["status"] in ("refined", "skipped"))
                    ]
                    if not valid:
                        data["state"] = "segmentation_failed"
                    else:
                        features = [describe(rgb, masks[i]) for i in valid]
                        pick: int | None = 0
                        if reference is not None:
                            pick, scores = associate(reference, features)
                            data["compared_candidates"] = [*valid]
                            data["similarities"] = [*scores]
                        if pick is None:
                            data["state"] = "unconfirmed"
                        else:
                            mask = masks[valid[pick]]
                            data["selected"] = valid[pick]
                            track += 1
                            if reference is None:
                                reference = features[pick]
                                data["state"] = "initialized"
                            else:
                                data["state"] = (
                                    "linked" if shot != last_seen_shot else "recovered"
                                )
            if mask is not None:
                # Keep propagation independent of optional high-resolution export.
                output = mask
                obj = next((o for o in objects if o.mask is mask), None)
                if obj is not None:
                    category = obj.category
                    anchor = Anchor.from_detection(now, rgb, obj, anchor)
                    data["category_id"] = category
                    data["detector_score"] = obj.score
                    if (
                        self.refine_masks
                        and self.detector is not None
                        and not data.get("crop_recovery")
                    ):
                        selected = [obj]
                        refine_sparse(self.detector, rgb, selected, 0.5)
                        output = selected[0].mask
                        data["refinement_iou"] = selected[0].refinement_iou
                data["mask_source"] = "rf_detr" if obj is not None else "grabcut"
                last_seen_shot = shot
                previous = rgb
                data.update(
                    entity_id=1,
                    track_id=track,
                    box_xyxy=[*bounds(output)],
                    area_fraction=float(output.mean()),
                )
                if self.directory is not None:
                    filename = f"{index:08d}.png"
                    ok, png = cv2.imencode(".png", output.astype(np.uint8) * 255)
                    if not ok:
                        raise RuntimeError("Cannot encode target mask")
                    with (self.directory / filename).open("xb") as stream:
                        stream.write(png.tobytes())
                    data["mask"] = filename
            else:
                previous = None
            yield Finding(
                topic="video.target.frame", kind="inference", span=item.span, data=data
            )
            if data["state"] == "ambiguous":
                return
        if not started:
            raise ValueError("--start-frame exceeds video length")
