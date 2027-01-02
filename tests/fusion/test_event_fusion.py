import json

import numpy as np
import pytest
from typer.testing import CliRunner

from framescope import Analysis, Finding, Report, TimeSpan
from framescope.fusion import TemporalEvents
from framescope.interfaces.cli import app
from framescope.interfaces.review import render_review


def row(topic, start, end, **data):
    return Finding(
        topic=topic, span=TimeSpan(start_us=start, end_us=end), kind="inference", data=data
    )


def report(*rows):
    return Report(
        source="example", analyses=(Analysis(analyzer="fixture", version="1", findings=rows),)
    )


def events(r):
    return [f.model_dump() for f in TemporalEvents().fuse(r).analyses[-1].findings[:-1]]


def action():
    return row(
        "video.action.interval",
        100000,
        420000,
        track_id=1,
        peak_us=300000,
        peak_diagonals_s=0.5,
        open_start=True,
        open_end=False,
    )


def test_track_scope_and_evidence():
    r = report(
        row("video.shot", 0, 500000),
        action(),
        row("video.tracking.track", 0, 430000, track_id=1, label="dog", shot=1),
        row("video.action.phase", 100000, 420000, track_id=1, phase="sustained"),
        row("video.action.phase", 100000, 420000, track_id=2, phase="accelerating"),
        row(
            "video.action.moment",
            300000,
            310000,
            peak=True,
            turn=False,
            track_id=1,
        ),
        row(
            "video.semantics.window",
            0,
            500000,
            shot=1,
            evidence=[{"time_us": 0}, {"time_us": 420000}],
            description={"action": "not sampled"},
        ),
        row(
            "video.semantics.detail",
            0,
            500000,
            shot=1,
            evidence=[{"time_us": 120000}],
            description={"action": "scene"},
        ),
        row(
            "video.tracking.gap",
            430000,
            480000,
            track_id=1,
            recovered=True,
            occlusion_candidate=False,
        ),
    )
    shot, a, g = events(r)
    assert shot["topic"] == "event.shot_review"
    d = a["data"]
    assert d["label"] == "dog" and d["source"] == "fixture#1" and d["open_start"]
    assert [x["phase"] for x in d["phases"]] == ["sustained"]
    assert d["moments"][0]["peak"]
    assert [c["action"] for c in d["context"]] == ["scene"]
    assert g["topic"] == "event.track_gap" and g["data"]["recovered"]
    fused = TemporalEvents().fuse(r)
    assert TemporalEvents().fuse(fused) == fused and fused.analyses[:-1] == r.analyses


def test_cut_gap_and_word_ownership():
    r = report(
        row("video.shot", 0, 500000),
        row("video.shot", 500000, 800000),
        row("video.motion.interval", 250000, 600000, state="moving", peak_us=490000),
        row("audio.gap", 450000, 470000),
        row("audio.speech.segment", 500000, 620000, text="test"),
        row("audio.speech.word", 510000, 530000, segment_start_us=500000),
        row("audio.speech.word", 510000, 530000, segment_start_us=495000),
    )
    results = events(r)
    a, b = [e for e in results if e["topic"] == "event.motion"]
    assert a["span"]["end_us"] == b["span"]["start_us"] == 500000
    assert not a["data"]["speech"]
    assert b["data"]["peak_us"] is None and len(b["data"]["speech"]) == 1
    assert next(e for e in results if e["topic"] == "event.speech")["data"]["words"] == [
        "fixture#5"
    ]


def test_no_events():
    assert events(report()) == []


def test_cli(make_video, tmp_path):
    path = make_video([10, 10, 200, 200])
    cli = CliRunner()
    result = cli.invoke(app, ["analyze", str(path), "--events"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert [a["analyzer"] for a in data["analyses"]] == [
        "media.ffprobe",
        "video.analysis",
        "temporal.events",
    ]
    saved = tmp_path / "test.json"
    saved.write_text(result.output, encoding="utf8")
    second = cli.invoke(app, ["events", str(saved)])
    assert second.exit_code == 0
    assert json.loads(second.output) == data


def test_low_contrast_edit(make_video):
    from framescope.analyzers.video.shots import Shots
    from framescope.pipeline import VideoAnalysis

    a = np.full((64, 96, 3), 100, np.uint8)
    a[:, :48] = 140
    b = a[:, ::-1].copy()
    for frames, count in [([a, a, b, b], 2), ([a, a, a + 40, a + 40], 1), ([a, a, b, a, a], 1)]:
        result = VideoAnalysis(Shots).analyze(make_video(frames))
        assert sum(f.topic == "video.shot" for f in result) == count


def test_alignment_reports_offsets_and_excludes_only_missing_audio():
    r = report(
        row("video.timeline", 0, 1000000, estimated_end=True),
        row("audio.timeline", -80000, 900000),
        row("audio.silence", 0, 300000),
        row("audio.gap", -50000, 10000),
        row("audio.gap", 400000, 450000),
        row("audio.gap", 430000, 480000),
    )
    data = TemporalEvents().fuse(r).analyses[-1].findings[-1].data
    assert data["timeline_alignment"] == {
        "audio_start_minus_video_us": -80000,
        "audio_end_minus_video_us": -100000,
        "video_end_estimated": True,
        "overlap_us": 900000,
        "gap_in_overlap_us": 90000,
        "video_audio_coverage": 0.81,
    }
    assert (
        TemporalEvents().fuse(report()).analyses[-1].findings[-1].data["timeline_alignment"]
        is None
    )


def test_shot_review_clips_evidence_and_preserves_original():
    source = report(
        row("video.shot", 0, 500),
        row("video.shot", 500, 1000),
        row("video.color", 0, 500),
        row("video.color", 500, 1000),
        row("audio.silence", 490, 510),
        row("video.quality.risk", 500, 700),
    )
    first, second = [
        e["data"]["evidence"] for e in events(source) if e["topic"] == "event.shot_review"
    ]
    assert [x["source"] for x in first] == ["fixture#2", "fixture#4"]
    assert first[-1]["end_us"] == 500
    assert second[-1]["start_us"] == 500
    assert second[1]["source"] == "fixture#5"
    assert TemporalEvents().fuse(TemporalEvents().fuse(source)) == TemporalEvents().fuse(source)


def test_target_review_groups_frames_and_escapes_text(tmp_path):
    query = "</script><script>alert(1)</script>"
    source = report(
        Finding(topic="video.target.request", kind="observation", data={"query": query}),
        row("video.target.frame", 200, 300, shot=1, state="initialized"),
        row("video.target.frame", 300, 400, shot=1, state="tracked"),
        row("video.target.frame", 400, 500, shot=2, state="lost"),
    )
    output = tmp_path / "targets.html"
    media = tmp_path / "a #1.mp4"
    media.touch()
    render_review(source, output, media)
    html = output.read_text(encoding="utf8")
    assert query not in html
    payload = json.loads(html.split('id="report">', 1)[1].split("</script>", 1)[0])
    assert payload["media"] == "./a%20%231.mp4"
    first, second = payload["shots"]
    assert first["start_us"] == 200 and first["end_us"] == second["start_us"] == 400
    assert second["evidence"][0]["data"]["state"] == "lost"
    assert payload["video.target.request"]["data"]["query"] == query


@pytest.mark.parametrize("ref", ["fixture#1", "fixture#99"])
def test_review_rejects_out_of_shot_or_missing_evidence(tmp_path, ref):
    source = report(
        row("event.shot_review", 0, 20, evidence=[{"topic": "audio.silence", "source": ref}]),
        row("audio.silence", 20, 40),
    )
    page = tmp_path / "report.html"
    with pytest.raises(ValueError, match="outside shot|Broken evidence"):
        render_review(source, page)
    assert not page.exists()
