"""Offline, local-only review built from the report's original finding references."""

import json
from pathlib import Path
from urllib.parse import quote

from framescope.core import Report


def render_review(report: Report, output: Path, media: Path | None = None) -> None:
    if output.suffix.lower() != ".html":
        raise ValueError("Choose a new .html file for the review")
    link = None
    if media is not None:
        if not media.is_file() or media.resolve().parent != output.resolve().parent:
            raise ValueError("Place the media file beside the HTML review")
        link = "./" + quote(media.name, safe="")
    refs = {f"{a.analyzer}#{i}": f for a in report.analyses for i, f in enumerate(a.findings)}
    shots = [r for r in refs.values() if r.topic == "event.shot_review"]
    if not shots:
        raise ValueError("Review requires a video report analyzed with --events")
    payload: dict[str, object] = {"file": report.source, "media": link, "shots": []}
    summary = {
        "video.timeline",
        "audio.timeline",
        "audio.loudness",
        "video.scopes",
        "video.tracking",
        "event.summary",
    }
    for row in refs.values():
        if row.topic in summary:
            payload[row.topic] = row.model_dump(mode="json")
    entries = []
    for shot in shots:
        links = shot.data.get("evidence")
        if not isinstance(links, list) or not shot.span:
            raise ValueError("Missing shot evidence")
        evidence = []
        for entry in links:
            if not isinstance(entry, dict):
                raise TypeError("Invalid shot evidence")
            ref = entry.get("source")
            if (
                not isinstance(ref, str)
                or ref not in refs
                or refs[ref].topic != entry.get("topic")
            ):
                raise ValueError("Broken evidence reference")
            evidence.append({**entry, "data": refs[ref].data})
        entries.append({**shot.span.model_dump(), "evidence": evidence})
    payload["shots"] = entries
    template = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    with output.open("x", encoding="utf8") as file:
        file.write(template.replace("__REPORT__", encoded))
