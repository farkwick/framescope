"""Link by time and identity. Co-occurrence alone never establishes causality."""

from pydantic import JsonValue

from framescope.core import TimeSpan

from .index import AUDIO_CONTEXT, Index, Row


def nearby(index: Index, peak: int, shot: TimeSpan, limit: int) -> list[JsonValue]:
    window = TimeSpan(
        start_us=max(shot.start_us, peak - limit), end_us=min(shot.end_us, peak + limit + 1)
    )
    links: list[JsonValue] = []
    for topic in ("audio.onset", "audio.beat"):
        candidates = (
            r
            for r in index[topic].overlap(window)
            if window.start_us <= r.span.start_us < window.end_us
            and not any(
                index["audio.gap"].overlap(
                    TimeSpan(
                        start_us=min(peak, r.span.start_us),
                        end_us=max(peak, r.span.start_us) + 1,
                    )
                )
            )
        )
        nearest = min(candidates, key=lambda r: abs(r.span.start_us - peak), default=None)
        if nearest is None:
            continue
        time = nearest.span.start_us
        links.append(
            {"source": nearest.ref, "topic": topic, "time_us": time, "offset_us": time - peak}
        )
    return links


def context(
    index: Index, span: TimeSpan, track: int | None, shot: int | None
) -> list[JsonValue]:
    links: list[JsonValue] = []
    for topic in (
        "video.semantics.frame",
        "video.semantics.window",
        "video.semantics.detail",
        "video.semantics.review",
    ):
        for r in index[topic].overlap(span):
            if shot is not None and r.data.get("shot") != shot:
                continue
            evidence = r.data.get("evidence")
            if topic == "video.semantics.review":
                if track is None or r.track == track:
                    links.append(
                        {"source": r.ref, "scope": "review", "status": r.data.get("status")}
                    )
                continue
            if not isinstance(evidence, list):
                continue
            times = []
            for item in evidence:
                if not isinstance(item, dict):
                    continue
                t = item.get("time_us")
                if isinstance(t, int) and span.start_us <= t < span.end_us:
                    times.append(t)
            if not times:
                continue
            desc = r.data.get("description")
            links.append(
                {
                    "source": r.ref,
                    "scope": "scene",
                    "sample_us": [*times],
                    "action": desc.get("action") if isinstance(desc, dict) else None,
                }
            )
    return links


def phases(index: Index, row: Row) -> list[JsonValue]:
    result: list[JsonValue] = []
    for phase in index["video.action.phase"].overlap(row.span):
        if phase.track == row.track and phase.inside(row.span):
            result.append(
                {
                    "phase": phase.data["phase"],
                    "start_us": phase.span.start_us,
                    "end_us": phase.span.end_us,
                    "source": phase.ref,
                }
            )
    return result


def sound_context(index: Index, span: TimeSpan) -> list[JsonValue]:
    """Intervals only. An acoustic tag is not a frame-accurate sync marker."""
    evidence: list[JsonValue] = []
    for topic in AUDIO_CONTEXT:
        for row in index[topic].overlap(span):
            left = max(row.span.start_us, span.start_us)
            right = min(row.span.end_us, span.end_us)
            if any(index["audio.gap"].overlap(TimeSpan(start_us=left, end_us=right))):
                continue
            evidence.append(
                {
                    "source": row.ref,
                    "topic": topic,
                    "label": row.data.get(
                        "label", row.data.get("speaker", row.data.get("trend"))
                    ),
                    "overlap_us": right - left,
                    "window_us": row.span.end_us - row.span.start_us,
                    "review": row.data.get("review"),
                    "relation": "temporal_overlap",
                }
            )
    return evidence


def impact_audio(
    index: Index, time: int, shot: TimeSpan, limit: int
) -> dict[str, JsonValue] | None:
    """Require a local onset and a non-ambiguous impact proposal covering both times."""
    for match in nearby(index, time, shot, limit):
        if not isinstance(match, dict) or match["topic"] != "audio.onset":
            continue
        onset = match["time_us"]
        assert isinstance(onset, int)
        point = TimeSpan(start_us=onset, end_us=onset + 1)
        for label in index["audio.semantic.event"].overlap(point):
            if (
                label.data.get("label") == "impact"
                and label.data.get("review") is False
                and label.span.start_us <= time < label.span.end_us
            ):
                return {
                    "onset": match["source"],
                    "semantic_source": label.ref,
                    "offset_us": onset - time,
                    "label": "impact",
                    "time_us": onset,
                }
    return None
