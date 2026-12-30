"""Create a chronological event layer without modifying source findings."""

from collections import Counter
from collections.abc import Iterator

from pydantic import JsonValue

from framescope.core import Analysis, Finding, Report, TimeSpan

from .index import REVIEW_TOPICS, Index, Row
from .links import context, impact_audio, nearby, phases, sound_context


def event(kind: str, span: TimeSpan, source: Row, **data: JsonValue) -> Finding:
    return Finding(
        topic="event." + kind, span=span, kind="inference", data={"source": source.ref, **data}
    )


def sound_events(index: Index) -> Iterator[Finding]:
    for row in index["audio.speech.segment"].rows:
        words = [
            w
            for w in index["audio.speech.word"].overlap(row.span)
            if w.data.get("segment_start_us") == row.span.start_us and w.inside(row.span)
        ]
        yield event(
            "speech",
            row.span,
            row,
            text=row.data.get("text"),
            language=row.data.get("language"),
            words=[w.ref for w in words],
        )
    for row in index["audio.silence"].rows:
        yield event("silence", row.span, row)

    # Only observed attacks are grouped. Do not infer the sound source.
    def group(items: list[Row]) -> Finding:
        peak = max(items, key=lambda x: float(str(x.data["relative_strength"])))
        return event(
            "sound",
            TimeSpan(start_us=items[0].span.start_us, end_us=items[-1].span.end_us),
            items[0],
            peak_us=peak.span.start_us,
            onsets=[x.ref for x in items],
        )

    batch: list[Row] = []
    for row in index["audio.onset"].rows:
        if batch:
            prev = batch[-1].span.start_us
            if row.span.start_us - prev > 1_000_000 or any(
                index["audio.gap"].overlap(TimeSpan(start_us=prev, end_us=row.span.end_us))
            ):
                yield group(batch)
                batch = []
        batch.append(row)
    if batch:
        yield group(batch)


def visual(index: Index, limit: int) -> Iterator[Finding]:
    for gap in index["video.tracking.gap"].rows:
        track = index.tracks.get(gap.track) if gap.track is not None else None
        yield event(
            "track_gap",
            gap.span,
            gap,
            track_id=gap.track,
            shot=track.data["shot"] if track else None,
            label=track.data["label"] if track else None,
            recovered=gap.data["recovered"],
            occlusion_candidate=gap.data["occlusion_candidate"],
        )
    for shot in index["video.shot"].rows:
        number = index.shots[shot.ref]
        actions = [
            r for r in index["video.action.interval"].overlap(shot.span) if r.inside(shot.span)
        ]
        rows = actions or [
            r
            for r in index["video.motion.interval"].overlap(shot.span)
            if r.data["state"] == "moving"
        ]
        for row in rows:
            span = TimeSpan(
                start_us=max(row.span.start_us, shot.span.start_us),
                end_us=min(row.span.end_us, shot.span.end_us),
            )
            t = row.data.get("peak_us")
            peak = t if isinstance(t, int) and span.start_us <= t < span.end_us else None
            data: dict[str, JsonValue] = {
                "shot": number,
                "shot_source": shot.ref,
                "peak_us": peak,
                "audio_matches": nearby(index, peak, shot.span, limit)
                if peak is not None
                else [],
                "speech": [s.ref for s in index["audio.speech.segment"].overlap(span)],
                "context": context(index, span, row.track, number),
            }
            if evidence := sound_context(index, span):
                data["audio_context"] = evidence
            if not actions:
                yield event("motion", span, row, **data)
                continue
            track = index.tracks.get(row.track) if row.track is not None else None
            moments: list[JsonValue] = []
            for m in index["video.action.moment"].overlap(span):
                if m.track == row.track and m.inside(span):
                    moments.append(
                        {
                            "source": m.ref,
                            "time_us": m.span.start_us,
                            "peak": m.data["peak"],
                            "turn": m.data["turn"],
                            "impact_candidate": m.data["impact_candidate"],
                            "audio_impact_match": impact_audio(
                                index, m.span.start_us, shot.span, limit
                            )
                            if m.data["impact_candidate"]
                            else None,
                        }
                    )
            if peak is not None:
                point = TimeSpan(start_us=peak, end_us=peak + 1)
                for r in index["video.shot_scale.frame"].overlap(point):
                    if r.track == row.track:
                        data["scale_at_peak"] = r.data["scale"]
                for r in index["video.camera_motion.step"].overlap(point):
                    data["camera_at_peak"] = {
                        k: r.data[k]
                        for k in ("mode", "direction", "scale_candidate", "roll_candidate")
                        if k in r.data
                    }
            yield event(
                "action",
                span,
                row,
                **data,
                track_id=row.track,
                label=track.data["label"] if track else None,
                track_source=track.ref if track else None,
                open_start=row.data["open_start"],
                open_end=row.data["open_end"],
                peak_diagonals_s=row.data["peak_diagonals_s"],
                phases=phases(index, row),
                moments=moments,
            )


def timeline_alignment(index: Index) -> dict[str, JsonValue] | None:
    """Compare presentation coverage only. Intent and content sync are unknown."""
    audio, video = index["audio.timeline"].rows, index["video.timeline"].rows
    if len(audio) != 1 or len(video) != 1:
        return None
    a, v = audio[0].span, video[0].span
    start, end = max(a.start_us, v.start_us), min(a.end_us, v.end_us)
    overlap = max(0, end - start)
    missing = 0
    cursor = start
    for gap in index["audio.gap"].rows:
        left, right = max(cursor, gap.span.start_us), min(end, gap.span.end_us)
        if right > left:
            missing += right - left
            cursor = right
    return {
        "audio_start_minus_video_us": a.start_us - v.start_us,
        "audio_end_minus_video_us": a.end_us - v.end_us,
        "video_end_estimated": video[0].data.get("estimated_end"),
        "overlap_us": overlap,
        "gap_in_overlap_us": missing,
        "video_audio_coverage": (overlap - missing) / (v.end_us - v.start_us),
    }


class TemporalEvents:
    name = "temporal.events"
    version = "5"

    def __init__(self, *, tolerance_us: int = 120000):
        if tolerance_us < 0:
            raise ValueError("Expected non-negative audio alignment tolerance")
        self.tolerance_us = tolerance_us

    def fuse(self, report: Report) -> Report:
        """Rebuild just the event layer, including for existing offline reports."""
        base = tuple(a for a in report.analyses if a.analyzer != self.name)
        index = Index(report)
        events = [*visual(index, self.tolerance_us), *sound_events(index)]
        for shot in index["video.shot"].rows:
            if index["video.color"].rows:
                links: list[JsonValue] = []
                for topic in REVIEW_TOPICS:
                    for row in index[topic].overlap(shot.span):
                        links.append(
                            {
                                "source": row.ref,
                                "topic": topic,
                                "start_us": max(row.span.start_us, shot.span.start_us),
                                "end_us": min(row.span.end_us, shot.span.end_us),
                            }
                        )
                events.append(
                    event(
                        "shot_review",
                        shot.span,
                        shot,
                        shot=index.shots[shot.ref],
                        evidence=links,
                    )
                )
            evidence = sound_context(index, shot.span)
            if evidence:
                events.append(
                    event(
                        "shot_audio",
                        shot.span,
                        shot,
                        shot=index.shots[shot.ref],
                        audio_context=evidence,
                        context=context(index, shot.span, None, index.shots[shot.ref]),
                    )
                )

        def key(f: Finding) -> tuple[int, int, str]:
            assert f.span
            return f.span.start_us, f.span.end_us, f.topic

        events.sort(key=key)
        findings = []
        for n, f in enumerate(events, 1):
            findings.append(f.model_copy(update={"data": {"event_id": f"E{n:05d}", **f.data}}))
        counts = Counter(f.topic for f in events)
        findings.append(
            Finding(
                topic="event.summary",
                kind="observation",
                data={
                    "events": len(events),
                    "counts": {k: v for k, v in counts.items()},
                    "audio_tolerance_us": self.tolerance_us,
                    "timeline_alignment": timeline_alignment(index),
                },
            )
        )
        layer = Analysis(analyzer=self.name, version=self.version, findings=tuple(findings))
        return Report(source=report.source, analyses=(*base, layer))
