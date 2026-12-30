"""Join visual descriptions to evidence by source time, retaining provenance."""

from collections.abc import Iterable, Iterator
from itertools import pairwise

from pydantic import JsonValue

from framescope.core import Finding, TimeSpan
from framescope.infrastructure.models.runtime import VisionSession
from framescope.media import VideoReader

from .cues import read_cues
from .description import Description, FrameDescription, check_text, describe, describe_frame
from .events import Observation, observation, plan
from .review import conflict
from .sampling import Sample, windows


def batches(
    samples: list[Sample], anchor: Sample, limit: int
) -> Iterator[tuple[str, list[Sample]]]:
    yield "video.semantics.frame", [anchor]
    if len(samples) == 1:
        return
    if len(samples) <= limit:
        yield "video.semantics.window", samples
        return
    main = [samples[0], samples[-1]]
    if limit > 2 and anchor not in main:
        main.insert(1, anchor)
    yield "video.semantics.window", main
    # Group neighboring event frames and include a reference frame without
    # changing shot boundaries or the inference backend's context settings.
    extra = [s for s in samples if s not in main]
    for offset in range(0, len(extra), limit - 1):
        chunk = extra[offset : offset + limit - 1]
        before = [s for s in samples if s.index < chunk[0].index]
        after = [s for s in samples if s.index > chunk[-1].index]
        context = before[-1:] + after[:1]
        yield (
            "video.semantics.detail",
            sorted(chunk + context[: limit - len(chunk)], key=lambda s: s.index),
        )


class Semantics:
    def __init__(
        self,
        session: VisionSession,
        *,
        window_us: int = 4_000_000,
        elements: bool = True,
        studio: bool = False,
    ):
        if window_us <= 0:
            raise ValueError("Expected positive semantic window")
        self.max_images = int(getattr(session, "max_images", 3))
        if self.max_images < 2:
            raise ValueError("Temporal semantics requires at least two images per request")
        self.session = session
        self.window_us = window_us
        self.elements = elements
        self.studio = studio

    def __call__(self, reader: VideoReader, findings: Iterable[Finding]) -> Iterator[Finding]:
        shots: list[TimeSpan] = []
        peaks: dict[int, float] = {}
        evidence: dict[int, dict[str, JsonValue]] = {}
        motion: dict[tuple[int, int], dict[str, JsonValue]] = {}
        frames: list[Observation] = []
        labels: dict[int, str] = {}
        for f in findings:
            yield f
            if f.span is None:
                continue
            ts = f.span.start_us
            d = f.data
            if f.topic == "video.shot":
                shots.append(f.span)
            elif f.topic == "video.motion.interval" and d["state"] == "moving":
                t, speed = d["peak_us"], d["peak_px_s"]
                if isinstance(t, int) and isinstance(speed, (float, int)):
                    peaks[t] = float(speed)
            elif f.topic == "video.subject_motion.step":
                track = d["track_id"]
                if isinstance(track, int):
                    motion[ts, track] = {
                        k: d[k] for k in ("state", "direction", "speed_px_s", "screen_px_s")
                    }
            elif f.topic == "video.shot_scale.frame":
                evidence.setdefault(ts, {})["framing"] = {
                    k: d[k] for k in ("track_id", "label", "scale", "area_fraction")
                }
            elif f.topic == "video.camera_motion.step":
                evidence.setdefault(ts, {})["camera_to_next"] = {
                    k: d[k]
                    for k in (
                        "mode",
                        "direction",
                        "follow_candidate",
                        "scale_candidate",
                        "roll_candidate",
                    )
                    if k in d
                }
            elif f.topic == "video.objects.frame":
                obs = observation(f.span, d)
                frames.append(obs)
                entries = d["instances"]
                if isinstance(entries, list):
                    for o in entries:
                        if isinstance(o, dict):
                            track, label = (
                                o.get("track_id"),
                                o.get("track_label", o.get("label")),
                            )
                            if isinstance(track, int) and isinstance(label, str):
                                labels[track] = label
                    evidence.setdefault(ts, {})["detected"] = [
                        item["label"] for item in entries if isinstance(item, dict)
                    ]
        if not shots:
            raise ValueError("Semantics requires Shots in VideoAnalysis")

        def reference(sample: Sample) -> dict[str, JsonValue]:
            ts = sample.span.start_us
            details = evidence.get(ts, {})
            framing = details.get("framing")
            track = framing.get("track_id") if isinstance(framing, dict) else None
            relative = motion.get((ts, track)) if isinstance(track, int) else None
            return {
                "primary_motion_to_next": relative,
                "frame": sample.index,
                "time_us": ts,
                "selection": sample.reason,
                "motion_peak_px_s": peaks.get(ts),
                **details,
            }

        dense = bool(
            frames
            and frames[0].span.start_us == shots[0].start_us
            and frames[-1].span.end_us == shots[-1].end_us
            and all(a.span.end_us == b.span.start_us for a, b in pairwise(frames))
        )
        targets = plan(frames, shots, self.window_us) if dense else {}
        last_reading = None
        for shot, pool in windows(reader, shots, peaks, self.window_us, targets):
            samples = [x for x in pool if x.reason != "reserve"]
            anchor = next(x for x in samples if x.reason in ("middle", "motion_peak"))
            groups = batches(samples, anchor, self.max_images)
            for topic, group in groups:
                details: dict[str, JsonValue] = {}
                if self.elements and topic == "video.semantics.frame":
                    result, status = describe_frame(self.session, group[0].jpeg)
                    if self.studio and last_reading != shot:
                        last_reading = shot
                        state, cues = read_cues(self.session, group[0].jpeg)
                        details["cues_status"] = state
                        details["cues"] = [c.model_dump(mode="json") for c in cues]
                    details["elements_status"] = status
                    if isinstance(result, FrameDescription):
                        details["text_check"] = check_text(self.session, group[0].jpeg, result)
                        details["elements"] = result.model_dump(
                            mode="json", exclude=set(Description.model_fields)
                        )
                else:
                    result = describe(self.session, [x.jpeg for x in group])
                span = TimeSpan(start_us=group[0].span.start_us, end_us=group[-1].span.end_us)
                yield Finding(
                    topic=topic,
                    kind="inference",
                    span=span,
                    data={
                        "model": self.session.model,
                        "shot": shot,
                        "description": result.model_dump(
                            mode="json", include=set(Description.model_fields)
                        ),
                        **details,
                        "evidence": [reference(x) for x in group],
                    },
                )

                if topic != "video.semantics.window" or not dense:
                    continue
                review = conflict(
                    result.action, frames[group[0].index : group[-1].index + 1], motion, labels
                )
                if review is None:
                    continue
                reserve = [x for x in pool if x.reason == "reserve"]
                if reserve:
                    extra = sorted(
                        [*reserve, group[-1], group[0]][: self.max_images],
                        key=lambda x: x.index,
                    )
                    review["evidence"] = [reference(x) for x in extra]
                    try:
                        review["supplement"] = describe(
                            self.session, [x.jpeg for x in extra]
                        ).model_dump(mode="json")
                    except (RuntimeError, OSError):
                        review["supplement_status"] = "failed"
                    else:
                        review["supplement_status"] = "completed"
                else:
                    review["supplement_status"] = "no_new_frames"
                yield Finding(
                    topic="video.semantics.review",
                    kind="inference",
                    span=span,
                    data={"model": self.session.model, "shot": shot, **review},
                )
