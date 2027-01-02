"""Join visual descriptions to evidence by source time, retaining provenance."""

from collections.abc import Iterable, Iterator
from itertools import pairwise

from pydantic import JsonValue

from framescope.core import Finding, TimeSpan
from framescope.infrastructure.models.runtime import VisionSession
from framescope.media import VideoReader

from .description import Description, FrameDescription, check_text, describe, describe_frame
from .events import Observation, observation, plan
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
    ):
        if window_us <= 0:
            raise ValueError("Expected positive semantic window")
        self.max_images = int(getattr(session, "max_images", 3))
        if self.max_images < 2:
            raise ValueError("Temporal semantics requires at least two images per request")
        self.session = session
        self.window_us = window_us
        self.elements = elements

    def __call__(self, reader: VideoReader, findings: Iterable[Finding]) -> Iterator[Finding]:
        shots: list[TimeSpan] = []
        peaks: dict[int, float] = {}
        evidence: dict[int, dict[str, JsonValue]] = {}
        motion: dict[tuple[int, int], dict[str, JsonValue]] = {}
        frames: list[Observation] = []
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
            elif f.topic == "video.objects.frame":
                obs = observation(f.span, d)
                frames.append(obs)
                if obs.primary is not None:
                    evidence.setdefault(ts, {})["primary_track_id"] = obs.primary
                entries = d["instances"]
                if isinstance(entries, list):
                    evidence.setdefault(ts, {})["detected"] = [
                        item["label"] for item in entries if isinstance(item, dict)
                    ]
        if not shots:
            raise ValueError("Semantics requires Shots in VideoAnalysis")

        def reference(sample: Sample) -> dict[str, JsonValue]:
            ts = sample.span.start_us
            details = evidence.get(ts, {})
            track = details.get("primary_track_id")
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
        for shot, samples in windows(reader, shots, peaks, self.window_us, targets):
            anchor = next(x for x in samples if x.reason in ("middle", "motion_peak"))
            groups = batches(samples, anchor, self.max_images)
            for topic, group in groups:
                details: dict[str, JsonValue] = {}
                if self.elements and topic == "video.semantics.frame":
                    result, status = describe_frame(self.session, group[0].jpeg)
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
