"""Link by time and identity. Co-occurrence alone never establishes causality."""

from pydantic import JsonValue

from framescope.core import TimeSpan

from .index import Index, Row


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
